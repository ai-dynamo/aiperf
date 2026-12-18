// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime composition around HTTP-bound endpoint requests.
//!
//! Endpoint adapters own decoded semantics, while [`HttpEndpointBinding`] owns
//! URL/body/lifecycle lowering and HTTP/SSE decoding. This module retains:
//! endpoint parsing, observer emission, usage/response aggregation, and the
//! scheduled result shape.

use std::cell::Cell;
use std::sync::Arc;
use std::task::{Context, Poll};

use aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata;
use anyhow::Result;
use bytes::Bytes;
use serde_json::Value;

use super::{ResponsesChainHead, ResponsesTurnOutcome};
use {
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::ProviderDispatchOrigin,
    aiperf_core::request_execution::dispatch::RawRequestExchange,
    aiperf_core::request_execution::dispatch::ReportPayload,
    aiperf_core::request_execution::dispatch::ReportResponseCapture,
    aiperf_core::request_execution::dispatch::RequestTokenCounts,
};

use aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
use aiperf_core::model::exchange::endpoint_models::RequestRecord as EndpointRequestRecord;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::model::exchange::measure::CaptureOverflowKind;
use aiperf_core::model::exchange::measure::DispatchFailure;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::RichTraceData;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::redact::redact_header_map;
use aiperf_core::model::exchange::transport::ResponseCapture;
use {
    crate::transports::endpoint_binding::HttpEndpointBinding,
    crate::transports::endpoint_binding::HttpEndpointBindingError,
    crate::transports::endpoint_binding::HttpEndpointRequest,
    crate::transports::endpoint_binding::HttpEndpointResponseFilter,
    crate::transports::endpoint_binding::MetadataHttpEndpointBinding,
    crate::transports::endpoint_binding::prepare_request,
};
use {
    aiperf_core::endpoints::EndpointDescriptor, aiperf_core::endpoints::PreparedEndpoint,
    aiperf_core::endpoints::SpecDecodeEngine, aiperf_core::endpoints::detect_spec_decode_engine,
    aiperf_core::endpoints::extract_spec_decode_stats, aiperf_core::endpoints::normalize_ids,
    aiperf_core::endpoints::parse_sglang_spec_decode_stats,
    aiperf_core::endpoints::parse_trtllm_spec_decode_stats,
    aiperf_core::endpoints::parse_vllm_spec_decode_stats,
};
use {
    aiperf_core::endpoints::models::EndpointResult,
    aiperf_core::endpoints::models::ExtractedPayload, aiperf_core::endpoints::models::Turn,
};
use {
    aiperf_core::endpoints::openai::ChatCaptureValidationError,
    aiperf_core::endpoints::openai::ChatToolCallAssembler,
    aiperf_core::endpoints::openai::ResponsesTextDedup,
    aiperf_core::endpoints::openai::validate_chat_capture,
};
use {
    aiperf_core::transport_http_wire::client::http_client::SseMessageFilter,
    aiperf_core::transport_http_wire::client::http_client::SseResponsePolicy,
};

use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::endpoint_models::FrameKind;
use aiperf_core::request_execution::dispatch::DispatchResult;
use {
    aiperf_core::model::exchange::measure::ModelResponseMetadata,
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    aiperf_core::model::exchange::measure::TurnResponseObserver,
};
use {
    aiperf_core::request_execution::reduce::EndpointReduceAccumulators,
    aiperf_core::request_execution::reduce::TokenEmitter,
    aiperf_core::request_execution::reduce::absorb_usage,
    aiperf_core::request_execution::reduce::assistant_message,
    aiperf_core::request_execution::reduce::capture_opted_in_empty_frame_usage,
    aiperf_core::request_execution::reduce::reduce_parsed_response,
    aiperf_core::request_execution::reduce::token_kind,
};
use {
    aiperf_core::request_execution::token_accounting::DeepJson,
    aiperf_core::request_execution::token_accounting::JsonSentRequest,
    aiperf_core::request_execution::token_accounting::SentInput,
    aiperf_core::request_execution::token_accounting::SentRequestInputs,
};

use aiperf_core::endpoints::chat_chunk::ChatChunk;
use aiperf_core::model::exchange::measure::Response;
use {
    crate::transports::http::sink::Request, crate::transports::http::sink::TransportSink,
    crate::transports::http::sink::absorb_responses_replay_metadata,
    crate::transports::http::sink::absorb_transport_error,
    crate::transports::http::sink::absorb_wire_response_metadata,
    crate::transports::http::sink::enforce_turn_data_policy,
    crate::transports::http::sink::normalize_finish_reason,
};
use {
    crate::transports::load_report::ORCA_LOAD_HEADER,
    crate::transports::load_report::parse_orca_load_report,
};

struct ChatCaptureSseFilter<'a, 'w, F> {
    production:
        Option<&'a mut aiperf_core::request_execution::dispatch::ResponseCaptureObservation<'w>>,
    projection: &'a mut Option<aiperf_core::request_execution::dispatch::PendingResponseProjection>,
    json_perf_ns: Option<i64>,
    malformed_json: bool,
    raw_limit: Option<usize>,
    raw_omitted: bool,
    streaming: bool,
    allows_event_fields: bool,
    allows_missing_content_type: bool,
    first_token: F,
    has_first_token: bool,
    max_bytes: usize,
    bytes: usize,
    record_capacity_bytes: usize,
    overflow: Option<CaptureOverflowKind>,
}

impl<F> ChatCaptureSseFilter<'_, '_, F> {
    fn json_failure(
        &mut self,
        error: aiperf_core::endpoints::openai::chat_json::ChatJsonError,
    ) -> ErrorDetails {
        match error {
            aiperf_core::endpoints::openai::chat_json::ChatJsonError::Allocation => {
                self.overflow = Some(CaptureOverflowKind::ResponseBytes);
                ErrorDetails::other("chat JSON semantic allocation envelope exceeded")
            }
            aiperf_core::endpoints::openai::chat_json::ChatJsonError::Malformed => {
                self.malformed_json = true;
                ErrorDetails::other("chat JSON response is malformed")
            }
        }
    }
}

impl<F> SseMessageFilter for ChatCaptureSseFilter<'_, '_, F>
where
    F: FnMut(i64, &SseMessage) -> bool,
{
    fn response_policy(&self) -> SseResponsePolicy {
        if !self.streaming {
            return SseResponsePolicy::ProjectedJson {
                max_error_body_bytes: self.max_bytes as u64,
                max_retained_body_bytes: self.raw_limit,
            };
        }
        SseResponsePolicy::Required {
            max_error_body_bytes: self.max_bytes as u64,
            max_frame_bytes: self.max_bytes,
            allows_missing_content_type: self.allows_missing_content_type,
        }
    }

    fn on_json_chunk(&mut self, bytes: &[u8]) -> Result<(), ErrorDetails> {
        if !bytes.is_empty()
            && let Some(production) = &mut self.production
        {
            let _ = production.mark_produced();
        }
        let result = match self.projection.as_mut() {
            Some(aiperf_core::request_execution::dispatch::PendingResponseProjection::Parsing(
                json,
            )) => json.push(bytes),
            _ => Err(aiperf_core::endpoints::openai::chat_json::ChatJsonError::Malformed),
        };
        result.map_err(|error| self.json_failure(error))
    }

    fn finish_json(&mut self, perf_ns: i64) -> Result<(), ErrorDetails> {
        self.json_perf_ns = Some(perf_ns);
        let result = match self.projection.take() {
            Some(aiperf_core::request_execution::dispatch::PendingResponseProjection::Parsing(
                json,
            )) => json.finish(),
            _ => Err(aiperf_core::endpoints::openai::chat_json::ChatJsonError::Malformed),
        };
        match result {
            Ok(json) => {
                *self.projection = Some(
                    aiperf_core::request_execution::dispatch::PendingResponseProjection::Ready(
                        json,
                    ),
                );
                Ok(())
            }
            Err(error) => Err(self.json_failure(error)),
        }
    }

    fn on_json_raw_omitted(&mut self) {
        self.raw_omitted = true;
        if let Some(production) = &mut self.production {
            let _ = production.mark_raw_omitted();
        }
    }

    fn on_frame_limit_exceeded(&mut self) {
        self.overflow = Some(CaptureOverflowKind::ResponseBytes);
    }

    fn remaining_record_bytes(&self) -> Option<usize> {
        Some(self.max_bytes.saturating_sub(self.bytes))
    }

    fn on_record_capacity(&mut self, capacity_bytes: usize) -> Result<(), ErrorDetails> {
        if self
            .bytes
            .checked_add(capacity_bytes)
            .is_none_or(|bytes| bytes > self.max_bytes)
        {
            self.overflow = Some(CaptureOverflowKind::ResponseBytes);
            return Err(ErrorDetails::sse(
                "chat response record allocation envelope exceeded",
            ));
        }
        self.record_capacity_bytes = capacity_bytes;
        Ok(())
    }

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, ttft_ns: i64, message: &SseMessage) -> Result<bool, ErrorDetails> {
        if !message.is_done()
            && message.data().is_some()
            && let Some(production) = &mut self.production
        {
            let _ = production.mark_produced();
        }
        let field_capacity = message.packets.iter().fold(0_usize, |total, packet| {
            total
                .saturating_add(packet.value.as_ref().map_or(0, String::capacity))
                .saturating_add(match &packet.name {
                    aiperf_core::model::exchange::measure::SseFieldName::Other(name) => {
                        name.capacity()
                    }
                    _ => 0,
                })
        });
        let field_list_capacity = if message.packets.spilled() {
            message
                .packets
                .capacity()
                .saturating_mul(std::mem::size_of::<
                    aiperf_core::model::exchange::measure::SseField,
                >())
        } else {
            0
        };
        self.bytes = self
            .bytes
            .saturating_add(field_capacity)
            .saturating_add(field_list_capacity);
        self.overflow = if self
            .bytes
            .checked_add(self.record_capacity_bytes)
            .is_none_or(|bytes| bytes > self.max_bytes)
        {
            Some(CaptureOverflowKind::ResponseBytes)
        } else {
            None
        };
        if self.overflow.is_some() {
            // RecordingSseHandler has not retained this message yet.
            return Err(ErrorDetails::sse("chat response safety cap exceeded"));
        }
        // Charge every packet before semantic rejection so independent wire
        // retention remains bounded even for rejected field names and values.
        for packet in &message.packets {
            use aiperf_core::model::exchange::measure::SseFieldName;
            let kind = match &packet.name {
                SseFieldName::Data | SseFieldName::Comment => continue,
                SseFieldName::Event if self.allows_event_fields => continue,
                SseFieldName::Event => "event",
                SseFieldName::Id => "id",
                SseFieldName::Retry => "retry",
                // Server-supplied names are not echoed into diagnostics.
                SseFieldName::Other(_) => "unknown",
            };
            return Err(ErrorDetails::sse(format!(
                "canonical capture rejects SSE `{kind}` field (data and comment fields; event fields for provider dialects)"
            )));
        }
        if !self.has_first_token {
            self.has_first_token = (self.first_token)(ttft_ns, message);
        }
        Ok(self.has_first_token)
    }
}

fn redact_load_report(
    mut report: aiperf_core::model::exchange::dispatch::ObservedLoadReport,
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
) -> aiperf_core::model::exchange::dispatch::ObservedLoadReport {
    report.raw = secrets.redact_text(&report.raw);
    // A secret-bearing metric name cannot be published as an identity.
    report
        .named_metrics
        .retain(|name, _| !secrets.contains_text(name));
    report
        .utilization
        .retain(|name, _| !secrets.contains_text(name));
    report
}

#[cfg(test)]
thread_local! {
    static CHAT_TYPED_DECODES: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
    static CHAT_CAPTURE_PEAK_CAPACITY: Cell<usize> = const { Cell::new(0) };
}

fn decode_chat_chunk(data: &str, perf_ns: i64) -> serde_json::Result<ChatChunk> {
    #[cfg(test)]
    CHAT_TYPED_DECODES.with(|decodes| decodes.borrow_mut().push(perf_ns));
    #[cfg(not(test))]
    let _ = perf_ns;
    serde_json::from_str(data)
}

fn is_transient_provider_status(status: u16) -> bool {
    status == 429 || (500..600).contains(&status)
}

/// The contiguous form of one body snapshot, materialized at most once.
///
/// A retained-view body copies its whole payload on every `into_contiguous()`,
/// and a single dispatch reads the same unchanged body for raw capture, the
/// Responses continuation rewrite and the system-prompt probe. The cache holds
/// that one copy; a rewrite replaces the body and must clear it.
fn materialized_body(
    cache: &mut Option<Bytes>,
    body: &aiperf_core::model::exchange::transport::body_views::WireBody,
) -> Bytes {
    cache
        .get_or_insert_with(|| body.clone().into_contiguous())
        .clone()
}

fn authored_responses_id(
    cache: &mut Option<Bytes>,
    body: &aiperf_core::model::exchange::transport::body_views::WireBody,
) -> Option<String> {
    use aiperf_core::transport_http_wire::responses::{
        authored_previous_response_id, may_have_authored_previous_response_id,
    };

    if !may_have_authored_previous_response_id(body.clone()) {
        return None;
    }
    authored_previous_response_id(&materialized_body(cache, body))
}

fn has_provider_transport_proof(error: &ErrorDetails) -> bool {
    match error.kind {
        ErrorKind::Connect
        | ErrorKind::Timeout
        | ErrorKind::SendTimeout
        | ErrorKind::Sse
        | ErrorKind::SseDepthLimit
        // An AWS eventstream failure is a provider stream failure,
        // same proof class as the SSE rows.
        | ErrorKind::AwsEventStream => true,
        ErrorKind::Http => error.code.is_some_and(is_transient_provider_status),
        ErrorKind::Cancelled
        | ErrorKind::Protocol
        | ErrorKind::Decode
        | ErrorKind::Other
        | ErrorKind::InvalidInferenceResult => false,
    }
}

fn ordinary_provider_origin(
    record: &RequestRecord,
    terminal: ReplayTerminalStatus,
    seen_content_frame: bool,
    parsed_any: bool,
) -> Option<ProviderDispatchOrigin> {
    (terminal == ReplayTerminalStatus::Failed
        && !seen_content_frame
        && !parsed_any
        && record
            .error
            .as_ref()
            .is_some_and(has_provider_transport_proof))
    .then(ProviderDispatchOrigin::evidenced_http_terminal)
}

/// Metadata absorption for a streamed chat chunk, equivalent to
/// [`absorb_wire_response_metadata`] on the same body but without a `Value`.
///
/// Deliberately narrow: content and reasoning deltas are `reduce_parsed_response`'s
/// job on this path, so appending them here too would emit every delta twice. Like
/// the generic reader, this takes `choices[0]` only.
///
/// `cached_prompt_tokens` is untouched because the caller only takes this path
/// for chunks with no `usage`, and the generic reader leaves it unchanged there.
fn absorb_chat_chunk_wire_metadata(chunk: &ChatChunk, metadata: &mut ModelResponseMetadata) {
    if let Some(response_id) = chunk
        .id
        .as_deref()
        .or(chunk.request_id.as_deref())
        .filter(|value| !value.is_empty())
    {
        // Streaming repeats one id per chunk; allocate only on a real change.
        if metadata.response_id.as_deref() != Some(response_id) {
            metadata.response_id = Some(response_id.to_string());
        }
    }
    if let Some(finish_reason) = chunk
        .choices
        .first()
        .and_then(|choice| choice.finish_reason.as_deref())
    {
        metadata.truncated = finish_reason == "length";
        if !finish_reason.is_empty() {
            metadata.finish_reason = Some(normalize_finish_reason(finish_reason));
        }
    }
}

/// Which plane captured the [`RequestRecord`] a reduction consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RecordSource {
    /// The client record plane's own dispatch.
    ClientPlane,
    /// A record the transparent model listener captured, replayed on the host.
    ListenerReplay,
}

impl RecordSource {
    /// Stable diagnostic name of the plane.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ClientPlane => "client_plane",
            Self::ListenerReplay => "listener_replay",
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Every plane that reached [`TransportSink::reduce_collected_record`] on
    /// this thread, in order: the executed proof that live dispatch and
    /// listener replay share one reduction.
    static REDUCTION_SOURCES: std::cell::RefCell<Vec<RecordSource>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

enum CanonicalSentBody<'a> {
    Bytes(&'a [u8]),
    Wire(&'a aiperf_core::model::exchange::transport::body_views::WireBody),
}

fn validated_sent_input_tokens(endpoint_id: &str, body: &Value) -> Option<usize> {
    let field = match endpoint_id {
        "vllm_generate" => "token_ids",
        "sglang_generate" | "sglang_runtime_v1" => "input_ids",
        _ => return None,
    };
    let ids = body.get(field)?.as_array()?;
    ids.iter()
        .all(|id| id.as_u64().is_some_and(|id| u32::try_from(id).is_ok()))
        .then_some(ids.len())
}

/// Inputs of the post-transport reduction shared by both planes.
struct RecordReduction<'a, A: ?Sized, B> {
    /// Endpoint-projected semantic JSON, kept separate from the raw request record.
    projected_json: Option<ServerResponse>,
    uuid: uuid::Uuid,
    /// Dataset-authored input length; the client ISL itself is counted from
    /// `sent_body` after the response.
    input_length: usize,
    /// The canonical JSON body that was sent, empty when unknown.
    sent_body: CanonicalSentBody<'a>,
    /// Whether `endpoint_metrics.num_images` is already established; otherwise
    /// it is read from `sent_body` after the response.
    image_count_known: bool,
    endpoint: &'a A,
    binding: &'a B,
    observer: &'a dyn RequestObserver,
    first_token_released: &'a Cell<bool>,
    on_first_token: &'a dyn Fn(i64),
    data_policy: TurnDataPolicy,
    /// Whether the endpoint reconstructs an assistant turn from this record.
    captures_turn: bool,
    /// The request was built with a one-token override (a priming request):
    /// a contentless 2xx reply is a completed answer, not an invalid result.
    asks_for_one_token: bool,
    /// The typed chat capture, when the request asked for one.
    chat_assembler: &'a mut Option<ChatToolCallAssembler>,
    /// Whether validated endpoint opt-in and the final request both permit storage chaining.
    store_requested: bool,
    endpoint_metrics: ObservedEndpointMetrics,
    /// Reduction state already accumulated by the streaming fold, when the
    /// transport folded each frame as it arrived instead of retaining it.
    streamed: Option<ReduceState>,
    request_url: &'a str,
    source: RecordSource,
}

/// The reduction's outputs that the caller still owns after every observer
/// event has been emitted.
struct ReducedRecord {
    end_ns: i64,
    chat_capture: Option<aiperf_core::model::exchange::measure::ChatCapture>,
    terminal: ReplayTerminalStatus,
    last_content_ns: Option<i64>,
    response_text: String,
    model_response: ModelResponseMetadata,
    observed_usage: ObservedUsage,
    continuation_response_id: Option<String>,
    provider_origin: Option<ProviderDispatchOrigin>,
    /// The oracle's record-level invalid-result classification for a 2xx
    /// exchange that produced no valid inference result
    /// (`ErrorDetails::invalid_inference_result`). Returned
    /// separately from the caller-owned `record` so metadata absorption and
    /// typed capture above observe the transport's own error state
    /// unchanged; the caller attaches it to the record afterwards.
    invalid_result_error: Option<ErrorDetails>,
}

/// Mutable state of one record's frame-by-frame reduction.
///
/// The retained-frame loop and the streaming fold both drive this state through
/// [`absorb_frame`], so a folded stream produces exactly the reduction its
/// retained frames would have produced. Only the state that outlives a single
/// frame lives here; per-frame decoded values stay on the stack.
#[derive(Debug, Default)]
struct ReduceState {
    /// Response frames this reduction has absorbed, retained or folded.
    frame_count: usize,
    /// Clock-ns of the last absorbed frame, content or not.
    last_frame_ns: Option<i64>,
    parsed_any: bool,
    seen_content_frame: bool,
    last_content_ns: Option<i64>,
    parse_failed: bool,
    response_error_observation:
        Option<aiperf_core::model::exchange::measure::error::ResponseErrorObservation>,
    response_text: String,
    model_response: ModelResponseMetadata,
    observed_usage: ObservedUsage,
    continuation_response_id: Option<String>,
    responses_stream_finished: bool,
    responses_failure_observed: bool,
    continuation_invalidated: bool,
    responses_cancelled_observed: bool,
    positive_output_usage_observed: bool,
    spec_decode_stats: Option<Value>,
    spec_decode_payload_count: usize,
    decoded_responses: Vec<ServerResponse>,
    sglang_output_prefix: Vec<u32>,
    responses_text_parts: ResponsesTextDedup,
    messages_usage: serde_json::Map<String, Value>,
}

impl ReduceState {
    fn new(requires_responses_stream_terminal: bool) -> Self {
        Self {
            responses_stream_finished: !requires_responses_stream_terminal,
            ..Self::default()
        }
    }
}

impl aiperf_core::request_execution::dispatch::PartialReduction for ReduceState {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// One response frame handed to [`absorb_frame`].
///
/// The retained path owns a [`Response`] item; the streaming fold holds the
/// decoded [`SseMessage`] before the transport would have wrapped and retained
/// it. Both decode through the binding's SSE entry point, so the reduction sees
/// the same `ServerResponse` either way.
#[derive(Clone, Copy)]
enum FrameRef<'f> {
    Response(&'f Response),
    Sse(&'f SseMessage),
}

impl<'f> FrameRef<'f> {
    fn perf_ns(self) -> i64 {
        match self {
            Self::Response(response) => response.perf_ns(),
            Self::Sse(message) => message.perf_ns,
        }
    }

    fn sse(self) -> Option<&'f SseMessage> {
        match self {
            Self::Response(Response::Sse(message)) => Some(message),
            Self::Response(_) => None,
            Self::Sse(message) => Some(message),
        }
    }

    fn is_sse(self) -> bool {
        matches!(self, Self::Sse(_) | Self::Response(Response::Sse(_)))
    }

    fn decode_with<B: HttpEndpointBinding + ?Sized>(self, binding: &B) -> Option<ServerResponse> {
        match self {
            Self::Response(response) => binding.decode_response(response),
            Self::Sse(message) => binding.decode_sse_response(message),
        }
    }
}

/// Immutable per-record context for [`absorb_frame`].
struct FrameContext<'a, A: ?Sized, B> {
    endpoint: &'a A,
    binding: &'a B,
    endpoint_id: &'static str,
    uuid: uuid::Uuid,
    obs: &'a dyn RequestObserver,
    to_relative_ns: &'a dyn Fn(i64) -> i64,
    first_token_released: &'a Cell<bool>,
    on_first_token: &'a dyn Fn(i64),
    start_ns: i64,
    produces_tokens: bool,
    captures_turn: bool,
    observes_responses_lifecycle: bool,
    captures_spec_decode: bool,
    store_requested: bool,
    data_policy: TurnDataPolicy,
    secrets: &'a aiperf_core::model::exchange::redact::SecretValues,
    chat_assembler: &'a mut Option<ChatToolCallAssembler>,
    projected_json: &'a mut Option<ServerResponse>,
}

/// Fold one response frame into `state`.
///
/// This is the single owner of per-frame reduction semantics. The retained
/// loop in [`TransportSink::reduce_collected_record`] and the streaming
/// [`ChatStreamFold`] both call it, so folding cannot diverge from retention.
fn absorb_frame<A, B>(
    state: &mut ReduceState,
    endpoint_metrics: &mut ObservedEndpointMetrics,
    ctx: &mut FrameContext<'_, A, B>,
    frame: FrameRef<'_>,
) -> anyhow::Result<()>
where
    A: RuntimeEndpointAdapter + ?Sized,
    B: HttpEndpointBinding,
{
    let ReduceState {
        frame_count,
        last_frame_ns,
        parsed_any,
        seen_content_frame,
        last_content_ns,
        parse_failed,
        response_error_observation,
        response_text,
        model_response,
        observed_usage,
        continuation_response_id,
        responses_stream_finished,
        responses_failure_observed,
        continuation_invalidated,
        responses_cancelled_observed,
        positive_output_usage_observed,
        spec_decode_stats,
        spec_decode_payload_count,
        decoded_responses,
        sglang_output_prefix,
        responses_text_parts,
        messages_usage,
    } = state;
    let endpoint = ctx.endpoint;
    let binding = ctx.binding;
    let endpoint_id = ctx.endpoint_id;
    let uuid = ctx.uuid;
    let data_policy = ctx.data_policy;
    let store_requested = ctx.store_requested;
    let captures_turn = ctx.captures_turn;
    let observes_responses_lifecycle = ctx.observes_responses_lifecycle;
    let captures_spec_decode = ctx.captures_spec_decode;
    let secrets = ctx.secrets;
    let emitter = TokenEmitter {
        uuid,
        produces_tokens: ctx.produces_tokens,
        start_ns: ctx.start_ns,
        obs: ctx.obs,
        to_relative_ns: ctx.to_relative_ns,
        first_token_released: ctx.first_token_released,
        on_first_token: ctx.on_first_token,
    };
    let chat_assembler = &mut *ctx.chat_assembler;
    let projected_json = &mut *ctx.projected_json;
    let chat_fast_path = endpoint_id == "chat" && !captures_turn;
    *frame_count = frame_count.saturating_add(1);
    *last_frame_ns = Some(frame.perf_ns());

    let mut typed_chunk = if chat_fast_path
        && let Some(message) = frame.sse()
        && !message.is_done()
        && let Some(data) = message.data()
    {
        match decode_chat_chunk(&data, message.perf_ns) {
            Ok(chunk) => Some(chunk),
            Err(_) => {
                if let Some(assembler) = chat_assembler.as_mut() {
                    assembler.reject_malformed_chunk();
                }
                None
            }
        }
    } else {
        None
    };
    // The typed path models only chunk objects (or object-less
    // bodies, which the chat compatibility shim treats as chunks).
    // Anything else — a complete `chat.completion` object, an error
    // body, an unknown object — is declined so it keeps flowing
    // through the generic extractor, per the chat_chunk.rs
    // declined-body contract: neither the metrics branch below nor
    // the typed capture assembler may swallow or reject a frame the
    // typed path does not model.
    let typed_chunk_is_modeled = typed_chunk.as_ref().is_some_and(|chunk| {
        matches!(
            chunk.object.as_deref(),
            Some("chat.completion.chunk") | None
        )
    });
    if !typed_chunk_is_modeled {
        typed_chunk = None;
    }
    if let (Some(assembler), Some(chunk)) = (chat_assembler.as_mut(), typed_chunk.as_ref()) {
        // The usage frame can also carry a delta. Push before the generic usage fallback.
        let _ = assembler.push_chunk(chunk);
        #[cfg(test)]
        CHAT_CAPTURE_PEAK_CAPACITY
            .with(|peak| peak.set(peak.get().max(assembler.retained_bytes())));
    }
    if let Some(message) = frame.sse()
        && let Some(mut chunk) = typed_chunk.take().filter(|chunk| {
            chunk.usage.is_none()
                && chunk.metrics.is_none()
                && chunk.sglext.is_none()
                && chunk
                    .choices
                    .iter()
                    .all(|choice| choice.speculative_decoding.is_none())
        })
    {
        absorb_chat_chunk_wire_metadata(&chunk, model_response);
        // Taken before the chunk is consumed below.
        let token_ids = chunk.take_token_ids();
        // Matches the generic parse: with no usage, a chunk yields a
        // ParsedResponse only when it carries response data or token
        // IDs. A plain role-only frame leaves `parsed_any` alone exactly
        // as before, while under `return_token_ids` both the empty-delta
        // control-token chunk and the role-only opener that carries the
        // prompt IDs are retained. Their diagnostic retention is
        // independent of HTTP content timing and request validity.
        let data = chunk.into_stream_response_data(endpoint.allow_empty_content());
        if data.is_some() || token_ids.output.is_some() || token_ids.prompt.is_some() {
            *parsed_any = true;
            let parsed = ParsedResponse {
                perf_ns: u64::try_from(message.perf_ns).unwrap_or_default(),
                data,
                usage: None,
                sources: None,
                output_token_ids: token_ids.output,
                prompt_token_ids: token_ids.prompt,
            };
            let frame_kind = reduce_parsed_response(
                &parsed,
                frame.perf_ns(),
                &emitter,
                EndpointReduceAccumulators {
                    response_text,
                    model_response,
                    endpoint_metrics,
                    observed_usage,
                    capture_first_content_chunk_usage: endpoint
                        .captures_first_content_chunk_usage(),
                },
            );
            let frame_kind = http_content_frame_kind(endpoint_id, &parsed, frame_kind);
            if frame_kind != FrameKind::Null {
                *last_content_ns = Some(frame.perf_ns());
            }
            *seen_content_frame |= frame_kind != FrameKind::Null;
            // An opted-in explicit empty chat chunk carries no tokens,
            // so the reduction above left it out of the token trace.
            // Record its arrival as a zero-token content frame so TTFT
            // and the shared timeline see the server-observed boundary.
            if parsed.data.as_ref().is_some_and(
                aiperf_core::model::exchange::endpoint_models::ResponseData::is_explicit_empty_content,
            ) {
                emitter.emit_opted_in_empty_content_frame(frame.perf_ns());
            }
        }
        return Ok(());
    }
    let Some(decoded) = projected_json.take().or_else(|| frame.decode_with(binding)) else {
        if endpoint_id != "chat"
            && let Some(message) = frame.sse()
            && !message.is_done()
            && message.data().is_some()
            && let Some(assembler) = chat_assembler.as_mut()
        {
            assembler.reject_malformed_chunk();
        }
        return Ok(());
    };
    #[expect(
        clippy::expect_used,
        reason = "invariant: the decoded response was pushed on the line above"
    )]
    let server_response: &ServerResponse = if captures_turn {
        decoded_responses.push(decoded);
        decoded_responses
            .last()
            .expect("just pushed a decoded response")
    } else {
        &decoded
    };
    if endpoint_id != "chat"
        && server_response.json.is_none()
        && let Some(message) = frame.sse()
        && !message.is_done()
        && message.data().is_some()
        && let Some(assembler) = chat_assembler.as_mut()
    {
        assembler.reject_malformed_chunk();
    }
    if let Some(value) = &server_response.json {
        if let Some(assembler) = chat_assembler.as_mut() {
            if endpoint_id != "chat" {
                let _ = assembler.push_provider_frame(endpoint_id, value);
            } else if !frame.is_sse() {
                let _ = assembler.push_complete_chat(value);
            }
        }
        if observes_responses_lifecycle {
            absorb_responses_replay_metadata(value, model_response);
            *responses_failure_observed |= responses_response_indicates_failure(value);
            *responses_cancelled_observed |= matches!(
                responses_response_source(value)
                    .get("status")
                    .and_then(Value::as_str),
                Some("cancelled" | "canceled")
            );
            *responses_stream_finished |= responses_stream_finished_event(value);
            *continuation_invalidated |= responses_continuation_invalidated(value);
            if *continuation_invalidated {
                *continuation_response_id = None;
            } else if let Some(response_id) =
                responses_continuation_response_id(value, store_requested)
            {
                *continuation_response_id = Some(response_id.to_string());
            }
        }
        if captures_spec_decode
            && let Some(stats) = extract_spec_decode_stats(value)
            && stats.as_object().is_some_and(|object| !object.is_empty())
        {
            *spec_decode_payload_count += 1;
            *spec_decode_stats = Some(stats.clone());
        }
        absorb_wire_response_metadata(value, endpoint_id, model_response);
    }
    let suppress_done_text = observes_responses_lifecycle
        && server_response
            .json
            .as_ref()
            .is_some_and(|value| responses_text_parts.suppress_done_text(value));
    let parsed_result = if suppress_done_text {
        Ok(Some(ParsedResponse {
            perf_ns: server_response.perf_ns,
            data: Some(
                aiperf_core::model::exchange::endpoint_models::ResponseData::Text {
                    text: String::new(),
                },
            ),
            ..Default::default()
        }))
    } else {
        parse_endpoint_response(endpoint, server_response)
    };
    let mut parsed = match parsed_result {
        Ok(parsed) => parsed,
        Err(error) => {
            // One warning per request: a server that repeats a malformed
            // chunk would otherwise log once per frame on the request worker.
            // Later failures on the same request stay visible at trace level.
            match (*parse_failed, data_policy.allow_content_diagnostics()) {
                (false, true) => tracing::warn!(
                    uuid = %uuid,
                    endpoint = endpoint.descriptor().id,
                    error = %secrets.redact_text(&error.to_string()),
                    "endpoint response parsing failed"
                ),
                (false, false) => tracing::warn!(
                    uuid = %uuid,
                    endpoint = endpoint.descriptor().id,
                    "restricted endpoint response parsing failed"
                ),
                (true, true) => tracing::trace!(
                    uuid = %uuid,
                    endpoint = endpoint.descriptor().id,
                    error = %secrets.redact_text(&error.to_string()),
                    "endpoint response parsing failed again"
                ),
                (true, false) => tracing::trace!(
                    uuid = %uuid,
                    endpoint = endpoint.descriptor().id,
                    "restricted endpoint response parsing failed again"
                ),
            }
            // The reference stops at its first parser failure. Do not
            // infer an observation from text, later failures, or the
            // compatibility fallback's synthesized object discriminator.
            if !*parse_failed
                && endpoint_id == "chat"
                && server_response.json.as_ref().is_some_and(|value| {
                    matches!(
                        value.get("object").and_then(Value::as_str),
                        Some("chat.completion" | "chat.completion.chunk")
                    )
                })
                && let aiperf_core::endpoints::models::EndpointError::ObservedInvalidResponse {
                    observation,
                    ..
                } = &error
            {
                *response_error_observation = Some(*observation);
            }
            *parse_failed = true;
            return Ok(());
        }
    };
    let Some(mut parsed) = parsed.take() else {
        return Ok(());
    };
    if endpoint.descriptor().id == "sglang_generate"
        && let Some(aiperf_core::model::exchange::endpoint_models::ResponseData::TokenIds {
            token_ids,
        }) = parsed.data.take()
    {
        parsed.data = Some(
            aiperf_core::model::exchange::endpoint_models::ResponseData::TokenIds {
                token_ids: normalize_ids(
                    endpoint.stream_output_mode(),
                    sglang_output_prefix,
                    token_ids,
                )?,
            },
        );
    }
    if endpoint_id == "messages"
        && let Some(usage) = parsed.usage.as_ref()
    {
        parsed.usage = Some(
            aiperf_core::endpoints::MessagesEndpoint.accumulate_stream_usage(messages_usage, usage),
        );
    }
    *parsed_any = true;
    let frame_kind = reduce_parsed_response(
        &parsed,
        frame.perf_ns(),
        &emitter,
        EndpointReduceAccumulators {
            response_text,
            model_response,
            endpoint_metrics,
            observed_usage,
            capture_first_content_chunk_usage: endpoint.captures_first_content_chunk_usage(),
        },
    );
    let frame_kind = http_content_frame_kind(endpoint_id, &parsed, frame_kind);
    // Latch positive provider-reported output usage per accepted
    // frame; the absorb inside the reduction is last-wins, so only a
    // sticky latch preserves an earlier positive report.
    *positive_output_usage_observed |= observed_usage
        .completion_tokens
        .is_some_and(|tokens| tokens > 0);
    if frame_kind != FrameKind::Null {
        *last_content_ns = Some(frame.perf_ns());
    }
    *seen_content_frame |= frame_kind != FrameKind::Null;
    if suppress_done_text {
        // A deduplicated done placeholder is a content frame in the
        // oracle (content_responses): its arrival must stay in the
        // token trace for ICL/TTST even though it carries no tokens.
        emitter.emit_empty_content_frame(frame.perf_ns());
    }
    // An opted-in explicit empty chat chunk on the generic path (a
    // non-typed body, e.g. agentic replay): record its arrival as a
    // zero-token content frame so TTFT and the shared timeline see the
    // server-observed boundary. Restricted to chat so the Responses
    // done placeholder above keeps its own latch behavior.
    if endpoint_id == "chat"
        && parsed.data.as_ref().is_some_and(
            aiperf_core::model::exchange::endpoint_models::ResponseData::is_explicit_empty_content,
        )
    {
        // The oracle's first-content-chunk usage walk treats this
        // retained frame as the chunk that set TTFT, so latch its
        // per-chunk usage (the typed fast path above only carries
        // usage-free chunks, so usage reaches here).
        capture_opted_in_empty_frame_usage(
            &parsed,
            endpoint.captures_first_content_chunk_usage(),
            observed_usage,
        );
        emitter.emit_opted_in_empty_content_frame(frame.perf_ns());
    }
    Ok(())
}

/// Streaming fold of one chat SSE stream into the record reduction.
///
/// Every decoded frame is handed to [`absorb_frame`] as it arrives and is not
/// retained, so the record's response vector stays empty and the whole stream's
/// per-frame allocation is released frame by frame instead of accumulating
/// until the post-response reduction.
struct ChatStreamFold<'a, A: ?Sized, B, F> {
    state: &'a mut ReduceState,
    endpoint_metrics: ObservedEndpointMetrics,
    ctx: FrameContext<'a, A, B>,
    first_token: F,
    has_first_token: bool,
}

impl<A, B, F> SseMessageFilter for ChatStreamFold<'_, A, B, F>
where
    A: RuntimeEndpointAdapter + ?Sized,
    B: HttpEndpointBinding,
    F: FnMut(i64, &SseMessage) -> bool,
{
    fn is_backpressured(&self) -> bool {
        // The reader must deliver every frame, not stop after the first token.
        true
    }

    fn retains_frames(&self) -> bool {
        false
    }

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, ttft_ns: i64, message: &SseMessage) -> Result<bool, ErrorDetails> {
        if !self.has_first_token {
            self.has_first_token = (self.first_token)(ttft_ns, message);
        }
        absorb_frame(
            &mut *self.state,
            &mut self.endpoint_metrics,
            &mut self.ctx,
            FrameRef::Sse(message),
        )
        .map_err(|error| {
            ErrorDetails::other(format!("streamed record reduction failed: {error}"))
        })?;
        Ok(self.has_first_token)
    }
}

/// One listener-captured record to replay through the client plane.
///
/// Reachable as [`crate::transports::http::sink::RecordReplayRequest`]; the enclosing module
/// stays crate-private so this is the only replayed-record surface the crate
/// publishes.
#[derive(Debug)]
pub struct RecordReplayRequest<'a> {
    /// Dispatch identity of the replayed call.
    pub uuid: uuid::Uuid,
    /// The worker-prepared endpoint the call is decoded as.
    pub endpoint: &'a PreparedEndpointReference,
    /// The effective wire model.
    pub model: &'a str,
    /// The forwarded request body, when the listener retained it completely.
    pub request_body: Option<&'a [u8]>,
    /// The request path, for diagnostics.
    pub request_path: &'a str,
    /// The captured record, already on the sink's clock timeline.
    pub record: RequestRecord,
}

trait RuntimeEndpointAdapter: Send + Sync {
    fn shared(&self) -> Arc<dyn PreparedEndpoint>;
    fn descriptor(&self) -> &'static EndpointDescriptor;
    fn is_multipart(&self) -> bool;
    fn streaming(&self) -> bool;
    fn capture_extra(&self) -> Option<&serde_json::Map<String, Value>>;
    fn use_server_token_count(&self) -> bool;
    fn warning_scope(&self) -> usize;
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload;
    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>>;
    fn stream_output_mode(&self) -> aiperf_core::endpoints::StreamOutputMode;
    fn build_assistant_turn(&self, record: &EndpointRequestRecord) -> EndpointResult<Option<Turn>>;
    fn captures_assistant_turn(&self) -> bool;
    fn captures_first_content_chunk_usage(&self) -> bool;
    /// Whether explicitly empty streaming chat content/reasoning is retained
    /// as a timed response frame (`endpoint.allow_empty_content`).
    fn allow_empty_content(&self) -> bool;
}

pub(super) struct EndpointDispatchHooks<'a> {
    observer: &'a dyn RequestObserver,
    on_first_token: &'a dyn Fn(i64),
    /// Optional captured client HTTP-start observation.
    on_transport_start: Option<&'a dyn Fn(i64)>,
    responses: Option<&'a dyn TurnResponseObserver>,
    data_policy: TurnDataPolicy,
    runtime_session_id: Option<&'a str>,
    continuation_fork_parent: Option<&'a str>,
}

impl<'a> EndpointDispatchHooks<'a> {
    pub(super) fn new(
        observer: &'a dyn RequestObserver,
        on_first_token: &'a dyn Fn(i64),
        responses: Option<&'a dyn TurnResponseObserver>,
        data_policy: TurnDataPolicy,
    ) -> Self {
        Self {
            observer,
            on_first_token,
            on_transport_start: None,
            responses,
            data_policy,
            runtime_session_id: None,
            continuation_fork_parent: None,
        }
    }

    /// Observe the captured client HTTP-start boundary (dispatch
    /// edges). The callback receives the same clock value the transport stamps
    /// as `start_perf_ns`.
    pub(super) fn with_transport_start(mut self, on_transport_start: &'a dyn Fn(i64)) -> Self {
        self.on_transport_start = Some(on_transport_start);
        self
    }

    pub(super) fn with_session(
        mut self,
        runtime_session_id: Option<&'a str>,
        continuation_fork_parent: Option<&'a str>,
    ) -> Self {
        self.runtime_session_id = runtime_session_id;
        self.continuation_fork_parent = continuation_fork_parent;
        self
    }
}

struct EndpointResponseFilter<'a, 'w, A>
where
    A: RuntimeEndpointAdapter + ?Sized,
{
    endpoint: &'a A,
    production: &'a mut aiperf_core::request_execution::dispatch::ResponseCaptureObservation<'w>,
    responses: Option<&'a dyn TurnResponseObserver>,
    first_token_released: &'a Cell<bool>,
    on_first_token: &'a dyn Fn(i64),
}

impl<A> HttpEndpointResponseFilter for EndpointResponseFilter<'_, '_, A>
where
    A: RuntimeEndpointAdapter + ?Sized,
{
    fn poll_ready(
        &mut self,
        context: &mut Context<'_>,
    ) -> Poll<Result<(), HttpEndpointBindingError>> {
        match self.responses {
            Some(responses) => responses.poll_ready(context).map(|result| {
                result.map_err(|_| {
                    HttpEndpointBindingError::from(ErrorDetails::other(
                        "normalized response consumer closed before terminal",
                    ))
                })
            }),
            None => Poll::Ready(Ok(())),
        }
    }

    fn start_send(
        &mut self,
        ttft_ns: i64,
        response: &ServerResponse,
    ) -> Result<bool, HttpEndpointBindingError> {
        let _ = self.production.mark_produced();
        let parsed = parse_endpoint_response(self.endpoint, response)
            .ok()
            .flatten();
        // Compute the first-token predicate before the frame is moved into the
        // consumer: `start_send` takes `ParsedResponse` by value, so moving it
        // avoids the deep clone (a `String`/`Vec<u32>` per generated token) the
        // transient frame never needed.
        let meaningful = parsed
            .as_ref()
            .is_some_and(|parsed| is_first_token_frame(self.endpoint, parsed));
        if let (Some(responses), Some(parsed)) = (self.responses, parsed)
            && parsed.data.is_some()
        {
            responses.start_send(parsed).map_err(|_| {
                HttpEndpointBindingError::from(ErrorDetails::other(
                    "normalized response consumer closed before terminal",
                ))
            })?;
        }
        if !meaningful {
            return Ok(false);
        }
        if !self.first_token_released.replace(true) {
            (self.on_first_token)(ttft_ns);
        }
        Ok(true)
    }
}

struct WorkerPreparedEndpointAdapter(Arc<dyn PreparedEndpoint>);

impl RuntimeEndpointAdapter for WorkerPreparedEndpointAdapter {
    fn shared(&self) -> Arc<dyn PreparedEndpoint> {
        self.0.clone()
    }

    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.0.descriptor()
    }

    fn is_multipart(&self) -> bool {
        super::is_multipart_endpoint(self.0.as_ref())
    }

    fn streaming(&self) -> bool {
        self.0.config().streaming()
    }

    fn capture_extra(&self) -> Option<&serde_json::Map<String, Value>> {
        self.0.config().as_raw().extra.as_ref()
    }

    fn use_server_token_count(&self) -> bool {
        self.0.config().as_raw().use_server_token_count
    }

    fn warning_scope(&self) -> usize {
        // Prepared endpoint objects stay owned by the run's table. Their
        // identity is warning-local only; no address reaches diagnostics.
        std::ptr::from_ref(self.0.as_ref()).cast::<()>().addr()
    }

    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        self.0.extract_payload_inputs(body)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        self.0.parse_response(response)
    }

    fn stream_output_mode(&self) -> aiperf_core::endpoints::StreamOutputMode {
        self.0.stream_output_mode()
    }

    fn build_assistant_turn(&self, record: &EndpointRequestRecord) -> EndpointResult<Option<Turn>> {
        self.0.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        self.0.captures_assistant_turn()
    }

    fn captures_first_content_chunk_usage(&self) -> bool {
        self.0.config().as_raw().per_chunk_usage
    }

    fn allow_empty_content(&self) -> bool {
        self.0.config().as_raw().allow_empty_content
    }
}

mod report_finalization;

impl TransportSink {
    pub(super) async fn dispatch_prepared_endpoint_collect_record_with_hooks_for_session(
        &self,
        req: Request,
        endpoint: Arc<dyn PreparedEndpoint>,
        model: &str,
        hooks: EndpointDispatchHooks<'_>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let endpoint = WorkerPreparedEndpointAdapter(endpoint);
        let binding =
            MetadataHttpEndpointBinding::from_prepared(endpoint.0.as_ref(), &self.base_urls, model)
                .with_prefer_default_base_urls(self.prefer_default_base_urls);
        self.dispatch_runtime_endpoint_collect_record_with_hooks(
            req, &endpoint, &binding, model, hooks, report,
        )
        .await
    }

    async fn dispatch_runtime_endpoint_collect_record_with_hooks<A, B>(
        &self,
        req: Request,
        endpoint: &A,
        binding: &B,
        model: &str,
        hooks: EndpointDispatchHooks<'_>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult>
    where
        A: RuntimeEndpointAdapter + ?Sized,
        B: HttpEndpointBinding,
    {
        let EndpointDispatchHooks {
            observer: obs,
            on_first_token,
            on_transport_start,
            responses,
            data_policy,
            runtime_session_id,
            continuation_fork_parent,
        } = hooks;
        report.data_policy = Some(data_policy);
        let _ = report.arm_native_observations();
        let _ = report.begin_response_capture();
        anyhow::ensure!(
            data_policy.retain_raw_exchange()
                || (!report.demand.raw_exchange && !report.demand.response_capture),
            "restricted HTTP content cannot be retained by reporting"
        );
        let Request {
            uuid,
            input_length,
            max_output_tokens,
            prompt_text,
            body,
            headers,
            parameters,
            endpoint_path,
            streaming,
            x_correlation_id,
            is_final_turn,
            response_capture,
            cancel_after_ns,
            url_index,
            image_count: mut known_image_count,
            num_choices: mut known_num_choices,
            current_turn_boundary,
            asks_for_one_token,
            ..
        } = req;
        obs.on_token_eligibility(
            uuid,
            endpoint.descriptor().tokenizes_input || endpoint.descriptor().requires_raw_token_ids,
            endpoint.descriptor().produces_tokens,
        );
        let capture_limits = match response_capture {
            ResponseCapture::Auto | ResponseCapture::TextOnly => None,
            ResponseCapture::ChatMessage {
                max_response_bytes,
                max_retained_bytes,
                max_tool_calls,
            } => Some((max_response_bytes, max_retained_bytes, max_tool_calls)),
        };
        obs.on_admit(uuid, self.relative_ns(self.clock.now_ns()), 0);

        let body = match body {
            Some(body) => body.into_wire_body()?,
            None => {
                // A synthetic prompt (including an explicitly empty one) can
                // be formatted here. Authored absence is not an empty prompt.
                let prompt = prompt_text.ok_or_else(|| {
                    anyhow::anyhow!(
                        "HTTP endpoint {:?} cannot dispatch absent request content",
                        endpoint.descriptor().id
                    )
                })?;
                let payload = aiperf_core::endpoints::chat_request_body(
                    &self.model,
                    &[("user", prompt.as_str())],
                    max_output_tokens,
                );
                Bytes::from(serde_json::to_vec(&payload)?).into()
            }
        };
        // One contiguous materialization per unchanged body snapshot. Raw
        // capture, the Responses continuation rewrite and the system-prompt
        // probe all read these same bytes, and every `into_contiguous()` on a
        // retained-view body copies the whole payload.
        let mut contiguous_body: Option<Bytes> = None;
        let initial = RawRequestExchange {
            request_payload: if self.captures_request_payload() {
                materialized_body(&mut contiguous_body, &body)
            } else {
                Bytes::new()
            },
            record: RequestRecord {
                secret_values: binding.secret_values(),
                ..RequestRecord::started(self.clock.now_ns())
            },
        };
        if let Some(exchange) = report.exchange_mut() {
            *exchange = initial;
        } else {
            let _ = report.capture_exchange(initial);
        }
        // Resolved provenance belongs to the surviving attempted exchange even
        // when validation or HTTP lowering fails before a prepared request exists.
        let authorization =
            match binding.url_authorization(endpoint_path.as_deref(), streaming, url_index) {
                Ok(authorization) => authorization,
                Err(error) => {
                    self.prepare_canonical_input(
                        uuid,
                        input_length,
                        body.clone(),
                        endpoint,
                        model,
                        report,
                    );
                    return Err(error.into());
                }
            };
        if let Some(authorization) = authorization
            && let Some(exchange) = report.exchange_mut()
        {
            exchange.record.secret_values = exchange.record.secret_values.union(
                &aiperf_core::model::exchange::redact::SecretValues::new(
                    std::iter::once(authorization.clone())
                        .chain(authorization.strip_prefix("Basic ").map(str::to_owned)),
                ),
            );
        }
        // The typed profile is the default; `extra.stream` can override it per
        // turn. Typed capture must use that effective value for validation and
        // for its projected-JSON/SSE response policy.
        if capture_limits.is_some() {
            let validation = validate_chat_capture(
                endpoint.descriptor().id,
                streaming,
                endpoint.capture_extra(),
            )
            .and_then(|()| {
                if responses.is_some() {
                    Err(ChatCaptureValidationError::ResponseObserver)
                } else {
                    Ok(())
                }
            });
            if let Err(error) = validation {
                self.prepare_canonical_input(
                    uuid,
                    input_length,
                    body.clone(),
                    endpoint,
                    model,
                    report,
                );
                return Err(error.into());
            }
        }
        // Chaining opt-in belongs to the validated endpoint configuration,
        // not per-turn extras. Still honor a final-body storage opt-out so a
        // turn cannot seed an id the server was asked not to retain.
        let endpoint_store_opted_in = endpoint
            .capture_extra()
            .and_then(|extra| extra.get("store"))
            .is_some_and(responses_store_truthy);
        let store_requested = endpoint_store_opted_in
            && responses_store_requested(&materialized_body(&mut contiguous_body, &body));
        // A DAG FORK branch that has never held continuation state seeds
        // itself with a COPY of the parent branch's chain head (oracle
        // `session_manager.seed_from_parent`: the copy lands once, at child
        // creation). The seed never re-fires — a branch whose chain broke
        // keeps the `Broken` marker, so a store:false completion or an
        // in-band failed response is followed by full local history, exactly
        // the oracle's `previous_response_id = None` assignment (live-proven
        // against the pinned oracle's UserSessionManager at 62510dc2b2;
        // the probe caught resp-1 being re-sent on BOTH child
        // turns). A wire failure keeps the last good id, as the oracle's
        // worker does. The parent's own entry is only read, so every sibling
        // chains it.
        if let (Some(session), Some(parent)) = (runtime_session_id, continuation_fork_parent)
            && !self.responses_branch_seen(endpoint.descriptor().id, session)
        {
            if let Some(parent_head) =
                self.responses_continuation(endpoint.descriptor().id, Some(parent))
            {
                self.seed_fork_responses_continuation(session, &parent_head);
            }
            self.inherit_fork_system_prompt(session, parent);
        }
        let automatic_head =
            self.responses_continuation(endpoint.descriptor().id, runtime_session_id);
        let inherited_prompt =
            self.responses_system_prompt(endpoint.descriptor().id, runtime_session_id);
        let current_turn_boundary = current_turn_boundary.map(|mut boundary| {
            if boundary.historical_system_prompt.is_none() {
                boundary.historical_system_prompt = inherited_prompt.clone();
            }
            boundary
        });
        // A live automatic head wins over any authored `previous_response_id`,
        // including null (seed-and-progress; escalated). Only a
        // headless turn probes the authored identity without building a DOM.
        let previous_response_id = match automatic_head {
            Some(head) => Some(head),
            None if endpoint.descriptor().id == "responses" => {
                authored_responses_id(&mut contiguous_body, &body).map(|id| ResponsesChainHead {
                    id,
                    // No served history is known to hold the prompt.
                    system_prompt_in_stored_history: false,
                    system_prompt: inherited_prompt,
                })
            }
            None => None,
        };
        // Whether the served history of this turn's response holds the verbatim
        // system prompt as an input item, recorded beside the continuation
        // head. A chained turn carries the predecessor's value forward; every
        // turn then re-reads the shipped body, because the endpoint (or a
        // compiled per-turn program) may have merged the prompt before the
        // transport saw it, and extras may replace `input`.
        let mut system_prompt_in_stored_history = false;
        let body = match previous_response_id {
            Some(ResponsesChainHead {
                id: previous_response_id,
                system_prompt_in_stored_history: stored_history_has_system_prompt,
                ..
            }) => {
                // Failed rewrites preserve accounting and warning once-state.
                // After successful rewriting, both select before HTTP send;
                // a later send failure does not roll back the warning latch.
                let body =
                    match aiperf_core::transport_http_wire::responses::with_previous_response_id(
                        &materialized_body(&mut contiguous_body, &body),
                        &previous_response_id,
                        stored_history_has_system_prompt,
                        current_turn_boundary.as_ref(),
                    ) {
                        Ok(continued) => {
                            system_prompt_in_stored_history =
                                continued.system_prompt_in_stored_history;
                            continued.body
                        }
                        Err(error) => {
                            self.prepare_canonical_input(
                                uuid,
                                input_length,
                                body.clone(),
                                endpoint,
                                model,
                                report,
                            );
                            return Err(error.into());
                        }
                    };
                // An authored id or response store echo can enable chaining
                // without endpoint opt-in. Only the server knows the retained context, so this
                // chained turn must use strict server counts even in client mode.
                // Validated storage opt-in already has the resolved profile's
                // server-count authority, including named profiles.
                // Warning suppression follows the dispatching endpoint's own
                // counting flag, independently of the storage promotion guard.
                if !endpoint.use_server_token_count()
                    && self
                        .responses_chaining_warnings
                        .borrow_mut()
                        .insert(endpoint.warning_scope())
                {
                    tracing::warn!(
                        "Responses chaining engaged without endpoint storage opt-in; metrics use server usage for chained turns"
                    );
                }
                if !endpoint_store_opted_in {
                    obs.on_server_token_count(uuid);
                }
                // The rewrite replaced the body, so the cached contiguous form
                // does not describe it.
                let _ = contiguous_body.take();
                body.into()
            }
            None => body,
        };
        // The oracle records `stored_history_has_system_prompt` from the built
        // payload, not from the lowering step, so a non-chained turn that
        // merged the prompt into an input item records it too. A dataset that
        // authored a `system` item without a configured prompt reports true;
        // that is harmless because no later body then carries `instructions`.
        //
        // Only a chained session can consume the flag, and only a non-final
        // turn has a later turn to consume it: gating here keeps the body copy
        // and JSON parse off every standalone and final Responses dispatch.
        if endpoint.descriptor().id == "responses" && runtime_session_id.is_some() && !is_final_turn
        {
            system_prompt_in_stored_history |=
                aiperf_core::transport_http_wire::responses::system_prompt_shipped_as_item(
                    &materialized_body(&mut contiguous_body, &body),
                );
        }
        // Tag content-server media URLs with rid/mi/dispatch-time so served
        // transfers correlate back to this request; external URLs and non-media
        // bodies are untouched.
        let (body, _) = match self.content_server_base.as_deref() {
            Some(base) => {
                let (body, tag) = super::tag_content_urls(
                    materialized_body(&mut contiguous_body, &body),
                    base,
                    &uuid.to_string(),
                    aiperf_core::transport_sdk::media_tag::dispatch_wall_ns(),
                );
                // Tagging rewrote the body, so the cached form is stale.
                let _ = contiguous_body.take();
                (body.into(), tag)
            }
            None => (body, None),
        };
        // This is the final canonical JSON boundary: prepared/raw bodies,
        // continuation rewrites, and media tags are complete, while HTTP
        // multipart lowering, signing, export, and sent-body accounting still
        // consume the result below. Multipart remains entirely untouched.
        let body = if let Some(field) = self.request_id_field
            && !endpoint.is_multipart()
        {
            let projection = match crate::transports::http::request_id::with_request_id(
                materialized_body(&mut contiguous_body, &body),
                field,
                &uuid.to_string(),
            ) {
                Ok(projection) => projection,
                Err(error) => {
                    self.prepare_canonical_input(
                        uuid,
                        input_length,
                        body.clone(),
                        endpoint,
                        model,
                        report,
                    );
                    return Err(error.into());
                }
            };
            if projection.projected {
                // The configured field is unrestricted: replacing `n`, `messages`,
                // or another semantic member invalidates facts derived from the
                // original body even when the request ID itself is the only value
                // the caller intended to add. Recompute from the final body.
                known_image_count = None;
                known_num_choices = None;
                contiguous_body = Some(projection.body.clone());
                projection.body.into()
            } else {
                body
            }
        } else {
            body
        };
        // When composition established the exact wire image count it is
        // trusted; otherwise `num_images` is read from the sent body after the
        // response. Client token accounting below retains only immutable owners;
        // its extraction and tokenizer work run in report resolution.
        let mut endpoint_metrics = ObservedEndpointMetrics {
            num_images: known_image_count
                .map(|count| count as usize)
                .filter(|count| *count > 0),
            ..ObservedEndpointMetrics::default()
        };
        let mut http_request = HttpEndpointRequest {
            body,
            headers,
            parameters,
            endpoint_path,
            streaming,
            correlation_id: x_correlation_id,
            request_id: Some(uuid.to_string()),
            is_final_turn,
            cancel_after_ns,
            url_index,
            reuse: self.connection_reuse,
        };
        self.prepare_canonical_input(
            uuid,
            input_length,
            http_request.body.clone(),
            endpoint,
            model,
            report,
        );
        if self.captures_request_payload()
            && let Some(exchange) = report.exchange_mut()
        {
            // `http_request.body` is this dispatch's body unless a rewrite above
            // replaced it; each rewrite clears or refreshes the cache, so the
            // shared materialization still describes it.
            exchange.request_payload = materialized_body(&mut contiguous_body, &http_request.body);
        }
        let prepared = match prepare_request(binding, &mut http_request).await {
            Ok(prepared) => {
                drop(http_request);
                prepared
            }
            Err(error) => return Err(error.into()),
        };
        // Taking the handle unconditionally would promote the assembled body —
        // `BytesMut::freeze()`-derived, so `len == capacity` and the first clone
        // heap-allocates a shared control block — on every dispatch of every
        // run, including the runs that export no raw artifact.
        // The sent body is read back after the response for the raw artifact,
        // the client ISL count, an unestablished image count, and the speculative
        // decoding request-n attribution guard for chat/completions.
        let sent_body = if self.captures_request_payload()
            || self.token_accounting.is_some()
            || known_image_count.is_none()
            || endpoint.descriptor().requires_raw_token_ids
            || matches!(endpoint.descriptor().id, "chat" | "completions")
        {
            prepared.retain_canonical_body()
        } else {
            aiperf_core::model::exchange::transport::body_views::WireBody::default()
        };
        let request_payload = if self.captures_request_payload() {
            sent_body.clone().into_contiguous()
        } else {
            Bytes::new()
        };
        let request_url = prepared.request_config().url.clone();
        if capture_limits.is_some() {
            let validation = (|| -> Result<()> {
                let canonical: Value = serde_json::from_slice(prepared.canonical_body())?;
                validate_chat_capture(endpoint.descriptor().id, streaming, canonical.as_object())?;
                Ok(())
            })();
            validation?;
        }

        if let Some(images) = endpoint_metrics.num_images {
            let _ = report.set_prepared_num_images(images);
        }
        // This one eager decode exists only to establish facts the compiled
        // request program cannot: a raw-token-id endpoint's exact ID count, an
        // image count composition did not establish, and a chat/completions
        // `n`. A graph producer reports `n` from the compiled envelope, so when
        // the image count is also known no fact remains and the body is not
        // decoded here at all.
        //
        // This gate establishes dispatch facts, not client ISL. Pending client
        // accounting retains the wire views without decoding; its independent
        // extraction and template/tokenizer work run only in report resolution.
        //
        // The post-response reduction also decodes lazily, but only for a
        // raw-token-id endpoint's ID count, an image count composition did not
        // establish, and the spec-decode attribution guard.
        let needs_body_facts = endpoint.descriptor().requires_raw_token_ids
            || known_image_count.is_none()
            || (matches!(endpoint.descriptor().id, "chat" | "completions")
                && known_num_choices.is_none());
        if needs_body_facts {
            #[cfg(test)]
            EAGER_BODY_DECODES.with(|count| count.set(count.get() + 1));
            let input_tokens = std::sync::Mutex::new(None);
            let sent = JsonSentRequest::from_wire_shared(
                &sent_body,
                std::sync::Arc::new(|value| {
                    if let Ok(mut tokens) = input_tokens.lock() {
                        *tokens = validated_sent_input_tokens(endpoint.descriptor().id, value);
                    }
                    endpoint.extract_payload_inputs(value)
                }),
                std::sync::Arc::new(|_| Ok(None)),
            );
            let extracted = sent.extracted();
            let single_choice = extracted
                .as_ref()
                .is_none_or(|inputs| inputs.num_choices == 1);
            if known_image_count.is_none()
                && let Some(images) = extracted
                    .as_ref()
                    .map(|inputs| inputs.image_count as usize)
                    .filter(|images| *images > 0)
            {
                let _ = report.set_prepared_num_images(images);
            }
            if matches!(endpoint.descriptor().id, "chat" | "completions") {
                let _ = report.set_prepared_single_choice(single_choice);
            }
            if let Some(tokens) = input_tokens.lock().ok().and_then(|tokens| *tokens) {
                let _ = report.set_prepared_input_tokens(tokens);
            }
        } else {
            #[cfg(test)]
            BODY_PARSE_SKIPS.with(|count| count.set(count.get() + 1));
            if matches!(endpoint.descriptor().id, "chat" | "completions")
                && let Some(num_choices) = known_num_choices
            {
                let _ = report.set_prepared_single_choice(num_choices == 1);
            }
        }
        let first_token_released = Cell::new(false);
        let mut capture_overflow = None;
        let mut malformed_json = false;
        let mut projected_json = None;
        let mut raw_omitted = false;
        let transport_start_ns = self.clock.now_ns();
        let exchange = RawRequestExchange {
            request_payload,
            record: RequestRecord {
                secret_values: prepared.request_config().secret_values.clone(),
                ..RequestRecord::started(transport_start_ns)
            },
        };
        // The captured client HTTP-start boundary, observed before the request
        // is sent. This is the same value the record exports as `start_perf_ns`
        // (dispatch-anchored dependency edges).
        if let Some(on_transport_start) = on_transport_start {
            on_transport_start(transport_start_ns);
        }
        if let Some(captured) = report.exchange_mut() {
            *captured = exchange;
        } else {
            let _ = report.capture_exchange(exchange);
        }
        let _ = report.begin_response_capture();
        let (
            mut outcome,
            native_response,
            error_details,
            control_error,
            continuation_response_id,
            continuation_wire_error,
            captures_turn,
            provider_origin,
        ) = {
            let captures_turn = match response_capture {
                ResponseCapture::Auto => !is_final_turn && endpoint.captures_assistant_turn(),
                ResponseCapture::TextOnly | ResponseCapture::ChatMessage { .. } => false,
            };
            let mut chat_assembler = capture_limits.map(|(raw, retained, cap)| {
                ChatToolCallAssembler::for_capture(raw, retained, cap, false)
            });
            // Folding replaces the retained response vector with a running
            // reduction, so it applies only when nothing else reads the frames:
            // no raw artifact, no canonical capture, no assistant-turn
            // reconstruction, and the ordinary streaming chat shape.
            let stream_fold = streaming
                && endpoint.streaming()
                && endpoint.descriptor().id == "chat"
                && !prepared.is_polling()
                && capture_limits.is_none()
                && responses.is_none()
                && !captures_turn
                && !self.retain_raw_responses.get();
            let mut streamed: Option<ReduceState> = None;
            {
                let (exchange, mut production, projection, partial_slot) = report.capture_parts();
                let RawRequestExchange { record, .. } = exchange.ok_or(
                    aiperf_core::request_execution::dispatch::RequestReportError::InvalidLifecycle,
                )?;
                let observe_first = |ttft_ns, response: &ServerResponse| {
                    // The shared first-token predicate, so this ordinary
                    // synchronous path latches at the same frame as the
                    // response-observer path (including an opted-in explicit
                    // empty chat chunk).
                    let meaningful = parse_endpoint_response(endpoint, response)
                        .ok()
                        .flatten()
                        .is_some_and(|parsed| is_first_token_frame(endpoint, &parsed));
                    if meaningful && !first_token_released.replace(true) {
                        on_first_token(ttft_ns);
                    }
                    meaningful
                };
                if let Some((max_response_bytes, _, _)) = capture_limits {
                    *projection = (!streaming).then(|| {
                        aiperf_core::request_execution::dispatch::PendingResponseProjection::Parsing(
                            Box::new(aiperf_core::endpoints::openai::chat_json::ChatJsonProjector::new(
                                max_response_bytes.get() as usize,
                            )),
                        )
                    });
                    let mut filter = ChatCaptureSseFilter {
                        production: Some(&mut production),
                        projection,
                        json_perf_ns: None,
                        malformed_json: false,
                        raw_limit: self
                            .retain_raw_responses
                            .get()
                            .then_some(max_response_bytes.get() as usize),
                        raw_omitted: false,
                        streaming,
                        allows_event_fields: endpoint.descriptor().id != "chat",
                        allows_missing_content_type: endpoint.descriptor().id == "responses",
                        first_token: |ttft_ns, message: &SseMessage| {
                            binding
                                .decode_sse_response(message)
                                .as_ref()
                                .is_some_and(|response| observe_first(ttft_ns, response))
                        },
                        has_first_token: false,
                        max_bytes: max_response_bytes.get() as usize,
                        bytes: 0,
                        record_capacity_bytes: 0,
                        overflow: None,
                    };
                    prepared
                        .dispatch_with_sse_filter(
                            &self.transport,
                            self.clock.clone(),
                            &mut filter,
                            record,
                        )
                        .await;
                    capture_overflow = filter.overflow;
                    malformed_json = filter.malformed_json;
                    raw_omitted = filter.raw_omitted;
                    let projection = match filter.projection.take() {
                        Some(
                            aiperf_core::request_execution::dispatch::PendingResponseProjection::Ready(
                                json,
                            ),
                        ) => Some(json),
                        Some(
                            aiperf_core::request_execution::dispatch::PendingResponseProjection::Parsing(
                                parser,
                            ),
                        ) => match parser.finish() {
                            Ok(json) => Some(json),
                            Err(_) => {
                                malformed_json = true;
                                None
                            }
                        },
                        None => None,
                    };
                    projected_json = projection.map(|json| {
                        ServerResponse::from_json(
                            u64::try_from(
                                filter.json_perf_ns.unwrap_or_else(|| self.clock.now_ns()),
                            )
                            .unwrap_or_default(),
                            json,
                        )
                    });
                } else if responses.is_some() {
                    let mut first_response_filter = EndpointResponseFilter {
                        endpoint,
                        production: &mut production,
                        responses,
                        first_token_released: &first_token_released,
                        on_first_token,
                    };
                    prepared
                        .dispatch_backpressured(
                            &self.transport,
                            self.clock.clone(),
                            binding,
                            &mut first_response_filter,
                            record,
                        )
                        .await;
                } else if stream_fold {
                    // Token eligibility was already published at dispatch entry
                    // with these exact values, before any frame could arrive, so
                    // the fold publishes no callback of its own and emits the
                    // same observer events as the retained path.
                    let fold_secrets = record.secret_values.clone();
                    let to_relative_ns = |ns| self.relative_ns(ns);
                    // The running reduction lives in the report so a dropped
                    // dispatch future still reconciles its partial content.
                    *partial_slot = Some(Box::new(ReduceState::new(false)));
                    #[expect(
                        clippy::expect_used,
                        reason = "invariant: the fold slot was set to a ReduceState on the line above"
                    )]
                    let fold_state = partial_slot
                        .as_mut()
                        .and_then(|slot| slot.as_any_mut().downcast_mut::<ReduceState>())
                        .expect("the fold slot was just initialized");
                    let mut fold = ChatStreamFold {
                        state: fold_state,
                        endpoint_metrics,
                        ctx: FrameContext {
                            endpoint,
                            binding,
                            endpoint_id: endpoint.descriptor().id,
                            uuid,
                            obs,
                            to_relative_ns: &to_relative_ns,
                            first_token_released: &first_token_released,
                            on_first_token,
                            start_ns: record.start_ns,
                            produces_tokens: endpoint.descriptor().produces_tokens,
                            captures_turn: false,
                            observes_responses_lifecycle: false,
                            captures_spec_decode: matches!(
                                endpoint.descriptor().id,
                                "chat" | "completions"
                            ),
                            store_requested,
                            data_policy,
                            secrets: &fold_secrets,
                            chat_assembler: &mut chat_assembler,
                            projected_json: &mut projected_json,
                        },
                        first_token: |ttft_ns: i64, message: &SseMessage| {
                            binding
                                .decode_sse_response(message)
                                .as_ref()
                                .is_some_and(|response| {
                                    let _ = production.mark_produced();
                                    observe_first(ttft_ns, response)
                                })
                        },
                        has_first_token: false,
                    };
                    prepared
                        .dispatch_with_sse_filter(
                            &self.transport,
                            self.clock.clone(),
                            &mut fold,
                            record,
                        )
                        .await;
                    record.folded_response_count = fold.state.frame_count;
                    record.folded_last_response_ns = fold.state.last_frame_ns;
                    let ChatStreamFold {
                        endpoint_metrics: folded_metrics,
                        ..
                    } = fold;
                    endpoint_metrics = folded_metrics;
                    streamed = partial_slot
                        .take()
                        // The fold slot holds the ReduceState installed above;
                        // anything else falls back to the retained replay.
                        .and_then(|slot| slot.into_any().downcast::<ReduceState>().ok())
                        .map(|state| *state)
                        // A 2xx response that is not an SSE stream — a server
                        // ignoring `stream: true`, or a JSON error envelope —
                        // is retained as `Response::Text` and never reaches the
                        // SSE filter, so the fold absorbs no frame. Handing the
                        // reduction an empty state would make it skip its frame
                        // loop and leave the retained body undecoded, turning a
                        // success into a content parse miss. Fall back to the
                        // retained replay instead, exactly as the cancellation
                        // reconciler already does.
                        .filter(|state| state.frame_count > 0);
                } else {
                    let mut first_response_filter = |ttft_ns, response: &ServerResponse| {
                        let _ = production.mark_produced();
                        observe_first(ttft_ns, response)
                    };
                    prepared
                        .dispatch(
                            &self.transport,
                            self.clock.clone(),
                            binding,
                            &mut first_response_filter,
                            record,
                        )
                        .await;
                };
            }
            if let Some(exchange) = report.exchange_mut() {
                normalize_retained_text(&mut exchange.record);
            }
            let _ = report.begin_native_observations();

            // Retain the pass-1 decoded responses when this endpoint reconstructs an
            // assistant turn, so the capture below reuses them instead of decoding
            // every buffered response a second time. The retained set is exactly
            // the successfully-decoded responses regardless of parse outcome, so a
            // response is pushed right after a successful decode (before any
            // parse-failure `continue`).
            // A reconstructed assistant turn is only ever read back as context for a
            // *later* turn of the same session (`multiturn` splices it into the next
            // request; `TurnDispatchOutcome::to_turn_response` forwards it to the
            // continuation hooks). It is not exported and no metric derives from it,
            // so on a session's final turn the reconstruction — parsing every buffered
            // response into `Value` maps and dropping them — is pure waste. Single-turn
            // workloads mark every request final, which is the common benchmark shape.
            // Only Auto needs dialect Value reconstruction; typed capture keeps the fast path.
            let projected_response_ns = projected_json
                .as_ref()
                .and_then(|response| i64::try_from(response.perf_ns).ok());
            let reduced = {
                let exchange = report.exchange_mut().ok_or(
                    aiperf_core::request_execution::dispatch::RequestReportError::InvalidLifecycle,
                )?;
                self.reduce_collected_record(
                    RecordReduction {
                        projected_json,
                        uuid,
                        input_length,
                        sent_body: CanonicalSentBody::Wire(&sent_body),
                        image_count_known: known_image_count.is_some(),
                        endpoint,
                        binding,
                        observer: obs,
                        first_token_released: &first_token_released,
                        on_first_token,
                        data_policy,
                        captures_turn,
                        asks_for_one_token,
                        chat_assembler: &mut chat_assembler,
                        store_requested,
                        endpoint_metrics,
                        streamed,
                        request_url: &request_url,
                        source: RecordSource::ClientPlane,
                    },
                    &exchange.record,
                )
            };
            let reduced = match reduced {
                Ok(reduced) => reduced,
                Err(error) => {
                    let settlement = match report.exchange() {
                        ReportPayload::Captured(exchange) => {
                            self.observe_failed_reduction(obs, uuid, &exchange.record)
                        }
                        _ => None,
                    };
                    if let Some(settlement) = settlement {
                        let _ = report.freeze_settlement(settlement);
                    }
                    return Err(error);
                }
            };
            let _ = report.finish_native_observations();
            let RawRequestExchange {
                request_payload,
                record,
            } = report.exchange_mut().ok_or(
                aiperf_core::request_execution::dispatch::RequestReportError::InvalidLifecycle,
            )?;
            let ReducedRecord {
                end_ns,
                chat_capture,
                terminal,
                last_content_ns,
                response_text,
                mut model_response,
                observed_usage,
                continuation_response_id,
                provider_origin,
                invalid_result_error,
            } = reduced;

            let prompt_tokens = observed_usage
                .prompt_tokens
                .and_then(|value| u64::try_from(value).ok());
            let completion_tokens = observed_usage
                .completion_tokens
                .and_then(|value| u64::try_from(value).ok());

            let chat_capture = chat_capture.map(|mut capture| {
                capture.retry_after = record.response_headers.get("retry-after").cloned();
                if let Some(kind) = capture_overflow {
                    capture.failure = Some(DispatchFailure::CaptureOverflow { kind });
                } else if malformed_json {
                    capture.failure = Some(DispatchFailure::MalformedStream);
                } else if let Some(error) = &record.error {
                    capture.failure = Some(DispatchFailure::Transport {
                        kind: error.kind,
                        status: record.status,
                    });
                }
                if capture.failure.is_some() {
                    capture.message = None;
                }
                Box::new(capture)
            });
            // Attach the record-level invalid-result classification after the
            // metadata absorption and typed capture above read the transport's
            // own error state. A capture-budget abort keeps its
            // existing overflow classification instead.
            // The oracle's continuation gate reads `record.has_error` in the
            // worker, before its record processor classifies a contentless
            // reply as invalid, so only the wire's own error counts there.
            let continuation_wire_error = record.error.is_some();
            if record.error.is_none()
                && let Some(error) = invalid_result_error.filter(|_| capture_overflow.is_none())
            {
                record.error = Some(error);
            }
            let mut http = http_trace(record);
            if let Some(perf_ns) = projected_response_ns {
                let offset = perf_ns.saturating_sub(record.start_ns);
                http.last_response_ns = Some(offset);
                http.agentx_metadata_end_offset_ns = Some(offset);
            }
            let native_response = NativeResponseMetadata {
                start_ns: Some(record.start_ns),
                end_ns: Some(end_ns),
                last_content_ns,
                prompt_tokens,
                completion_tokens,
                http,
                trace_data: self
                    .trace_export
                    .then(|| rich_trace(record, data_policy))
                    .flatten(),
                cancellation_ns: record.cancellation_ns,
            };
            let control_error = record.error.clone();
            let completion_error =
                aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                    record,
                );
            enforce_turn_data_policy(data_policy, request_payload, record, &mut model_response);
            let error_details = record.error.clone().map(|mut error| {
                error.message = record.secret_values.redact_text(&error.message);
                error
            });
            let outcome = TurnDispatchOutcome {
                completion_error,
                start_ns: record.start_ns,
                end_ns,
                last_content_ns,
                terminal,
                response_text,
                model_response,
                chat_capture,
                prompt_tokens,
                completion_tokens,
                http,
            };
            // `http_trace` above already took the trace facts, and the only other
            // reader (RunCapture::record_http_exchange) drops these behind its own
            // raw-artifact guard. Release them on this worker so they are not freed
            // on whichever thread later consumes the record -- under Centralized that
            // is the single coordinator, which serializes every request's response
            // strings through one allocator.
            if raw_omitted {
                // Publish the retention gap, never semantic replacement bytes.
                record.raw_omitted_due_to_resource_limit = true;
                *request_payload = Bytes::new();
                record.responses = Vec::new();
                record.trailing_wire_only_responses = 0;
            } else if !self.retain_raw_responses.get() {
                record.responses = Vec::new();
                record.trailing_wire_only_responses = 0;
            }
            (
                outcome,
                native_response,
                error_details,
                control_error,
                continuation_response_id,
                continuation_wire_error,
                captures_turn,
                provider_origin,
            )
        };
        let terminal = outcome.terminal;
        obs.on_operation_settled(
            uuid,
            terminal,
            self.relative_ns(outcome.start_ns),
            self.relative_ns(outcome.end_ns),
        );
        let _ = report.freeze_settlement(OperationSettlement {
            terminal,
            at_ns: self.relative_ns(outcome.end_ns),
        });
        let _ = report.freeze_control(control_error.as_ref());
        obs.on_response_settled(uuid);
        report.native_response = Some(native_response);
        report.error_details = error_details;
        if let RequestTokenCounts::Pending(counts) = &mut report.counts
            && let Err(error) = counts.set_response(&outcome.model_response)
        {
            report.latch_report_error(
                aiperf_core::request_execution::dispatch::RequestReportError::TokenCounts(error),
            );
        }
        let mut counted_content_is_unchanged = true;
        if let ReportPayload::Captured(exchange) = report.exchange() {
            let secrets = &exchange.record.secret_values;
            outcome.response_text = secrets.redact_text(&outcome.response_text);
            outcome.model_response.content = outcome.model_response.content.take().map(|text| {
                let redacted = secrets.redact_text(&text);
                counted_content_is_unchanged = redacted == text;
                redacted
            });
            outcome.model_response.reasoning = outcome
                .model_response
                .reasoning
                .take()
                .map(|text| secrets.redact_text(&text));
            outcome.model_response.error_message = outcome
                .model_response
                .error_message
                .take()
                .map(|text| secrets.redact_text(&text));
        }
        if report.demand.response_capture {
            // Reports retain the singular projection. Move the ordered turn
            // out of the report-only clone, then restore it for continuation.
            let assistant_raw_messages = outcome.model_response.assistant_raw_messages.take();
            let _ = report.capture_response(ReportResponseCapture {
                flat_response_text: outcome.response_text.clone(),
                model_response: outcome.model_response.clone(),
            });
            outcome.model_response.assistant_raw_messages = assistant_raw_messages;
        }
        let needs_required_reply = terminal == ReplayTerminalStatus::Completed
            && (captures_turn
                || outcome
                    .chat_capture
                    .as_ref()
                    .is_some_and(|capture| capture.message.is_some()));
        if !data_policy.retain_raw_exchange() {
            let counts = std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested);
            match counts {
                RequestTokenCounts::Pending(counts) => match counts.resolve_required().await {
                    Ok(counts) => {
                        if needs_required_reply && counted_content_is_unchanged {
                            outcome.model_response.client_output_tokens =
                                counts.visible.as_ref().and_then(|visible| visible.output);
                        }
                        report.counts = RequestTokenCounts::Ready(counts);
                    }
                    Err(error) => {
                        report.latch_report_error(
                            aiperf_core::request_execution::dispatch::RequestReportError::TokenCounts(
                                error,
                            ),
                        );
                        if needs_required_reply && counted_content_is_unchanged {
                            return Err(error.into());
                        }
                    }
                },
                counts => report.counts = counts,
            }
        } else if needs_required_reply && counted_content_is_unchanged {
            // Only output is causal to the next turn. Retain report-only input
            // work in place so neither its cost nor failure delays continuation.
            let visible = match &mut report.counts {
                RequestTokenCounts::Pending(counts) => counts.resolve_visible_required().await,
                RequestTokenCounts::Ready(counts) => Ok(counts.visible),
                RequestTokenCounts::NotRequested => Ok(None),
            };
            match visible {
                Ok(Some(counts)) => outcome.model_response.client_output_tokens = counts.output,
                Ok(None) => {}
                Err(error) => {
                    report.latch_report_error(
                        aiperf_core::request_execution::dispatch::RequestReportError::TokenCounts(
                            error,
                        ),
                    );
                    return Err(error.into());
                }
            }
        }
        // Deliberately after the shared reduction, so listener replay (which
        // runs the same reduction) never commits a continuation. No observer
        // reads this worker-local map; the session's next dispatch does.
        self.commit_responses_continuation(
            endpoint.descriptor().id,
            runtime_session_id,
            is_final_turn,
            if continuation_wire_error {
                ResponsesTurnOutcome::WireError
            } else {
                ResponsesTurnOutcome::Returned {
                    response_id: continuation_response_id.as_deref(),
                    system_prompt_in_stored_history,
                    system_prompt: current_turn_boundary
                        .as_ref()
                        .and_then(|boundary| boundary.historical_system_prompt.clone()),
                }
            },
        );
        Ok(DispatchResult {
            grpc_commit: None,
            outcome,
            provider_origin,
        })
    }

    /// Prepare attempted canonical input without submitting report-only work.
    ///
    /// Retains immutable wire views and the exact dialect, never a decoded
    /// payload. Extraction, template rendering and counting happen only when
    /// report work resolves, including after failed or cancelled attempts.
    fn prepare_canonical_input<A: RuntimeEndpointAdapter + ?Sized>(
        &self,
        uuid: uuid::Uuid,
        input_length: usize,
        body: aiperf_core::model::exchange::transport::body_views::WireBody,
        endpoint: &A,
        model: &str,
        report: &mut PendingRequestReport,
    ) {
        if !matches!(report.counts, RequestTokenCounts::NotRequested) {
            return;
        }
        // The oracle tokenizes each request with the tokenizer of the model it
        // names (`InferenceResultParser.get_tokenizer(request_record.model_name)`),
        // so a multi-model run resolves its accounting per dispatch. A run with
        // no per-model table returns itself here and allocates nothing.
        if let Some(accounting) = self.token_accounting.as_ref().map(|a| a.for_model(model)) {
            let sent = SentInput::Json {
                body,
                endpoint: endpoint.shared(),
                deep: DeepJson::Allow,
            };
            report.counts = RequestTokenCounts::Pending(
                accounting.prepare(
                    self.clock.as_ref(),
                    uuid,
                    None,
                    (endpoint.descriptor().tokenizes_input
                        || endpoint.descriptor().requires_raw_token_ids)
                        .then_some((sent, input_length)),
                ),
            );
        }
    }

    fn observe_failed_reduction(
        &self,
        observer: &dyn RequestObserver,
        uuid: uuid::Uuid,
        record: &RequestRecord,
    ) -> Option<OperationSettlement> {
        let end_ns = record.end_ns?;
        let terminal = ReplayTerminalStatus::Failed;
        observer.on_operation_settled(
            uuid,
            terminal,
            self.relative_ns(record.start_ns),
            self.relative_ns(end_ns),
        );
        Some(OperationSettlement {
            terminal,
            at_ns: self.relative_ns(end_ns),
        })
    }

    /// The post-transport reduction of one complete [`RequestRecord`]: every
    /// observer event (tokens, usage, speculative-decoding and load reports,
    /// endpoint metrics, visible-token counts, terminal) and the endpoint's
    /// response reconstruction.
    ///
    /// This is the single owner of how a record becomes metrics. The live
    /// client plane calls it right after dispatch, and listener replay
    /// ([`TransportSink::replay_record`]) calls it with a record the
    /// transparent model listener captured, so both planes share TTFT, ITL,
    /// token, and terminal semantics by construction. `source` names the
    /// plane on the `classified endpoint dispatch` debug event.
    fn reduce_collected_record<A, B>(
        &self,
        input: RecordReduction<'_, A, B>,
        record: &RequestRecord,
    ) -> Result<ReducedRecord>
    where
        A: RuntimeEndpointAdapter + ?Sized,
        B: HttpEndpointBinding,
    {
        let RecordReduction {
            mut projected_json,
            uuid,
            input_length: _input_length,
            sent_body,
            image_count_known,
            endpoint,
            binding,
            observer: obs,
            first_token_released,
            on_first_token,
            data_policy,
            captures_turn,
            asks_for_one_token,
            chat_assembler,
            store_requested,
            mut endpoint_metrics,
            streamed,
            request_url,
            source,
        } = input;
        let inference_responses = record.inference_responses().ok_or(
            aiperf_core::request_execution::dispatch::RequestReportError::InvalidLifecycle,
        )?;
        anyhow::ensure!(
            record.trailing_wire_only_responses == 0 || projected_json.is_none(),
            "raw-only wire evidence cannot become a modeled response projection"
        );
        let input_token_eligible =
            endpoint.descriptor().tokenizes_input || endpoint.descriptor().requires_raw_token_ids;
        obs.on_token_eligibility(
            uuid,
            input_token_eligible,
            endpoint.descriptor().produces_tokens,
        );
        // One post-response decode of the sent body, shared by the image count
        // and the client ISL count (Python decodes `payload_bytes` once per
        // record for both).
        let sent_input_tokens = std::sync::Mutex::new(None);
        let extract = |body: &Value| {
            if endpoint.descriptor().requires_raw_token_ids
                && let Ok(mut tokens) = sent_input_tokens.lock()
            {
                *tokens = validated_sent_input_tokens(endpoint.descriptor().id, body);
            }
            endpoint.extract_payload_inputs(body)
        };
        let sent = match sent_body {
            CanonicalSentBody::Bytes(bytes) => JsonSentRequest::new_shared(
                bytes,
                std::sync::Arc::new(extract),
                std::sync::Arc::new(|_| Ok(None)),
            ),
            CanonicalSentBody::Wire(body) => JsonSentRequest::from_wire_shared(
                body,
                std::sync::Arc::new(extract),
                std::sync::Arc::new(|_| Ok(None)),
            ),
        };
        if endpoint.descriptor().requires_raw_token_ids {
            let _ = sent.extracted();
        }
        if !image_count_known {
            endpoint_metrics.num_images = sent
                .extracted()
                .map(|inputs| inputs.image_count as usize)
                .filter(|count| *count > 0);
        }
        let endpoint_id = endpoint.descriptor().id;
        // Responses-API lifecycle interpretation (stream-terminal events,
        // failure statuses, continuation ids) is defined only for the
        // `responses` endpoint. Other endpoints carry their own `status` field
        // semantics — a video job's `queued`/`in_progress` is progress, not a
        // Responses failure — so the observation is scoped exactly like
        // `captures_spec_decode` below.
        let observes_responses_lifecycle = endpoint_id == "responses";
        let captures_spec_decode = matches!(endpoint_id, "chat" | "completions");
        let to_relative_ns = |ns| self.relative_ns(ns);
        let captures_complete_chat = chat_assembler.is_some()
            && endpoint_id == "chat"
            && (projected_json.is_some()
                || inference_responses
                    .iter()
                    .any(|response| matches!(response, Response::Text(_))));
        // A timestamp-only iteration slot lets both existing reducers consume
        // the projected Value without serializing it or replacing raw evidence.
        let projected_frame = projected_json.as_ref().map(|response| {
            Response::Text(aiperf_core::model::exchange::measure::TextResponse {
                perf_ns: i64::try_from(response.perf_ns).unwrap_or_default(),
                text: String::new(),
                body: Bytes::new(),
                content_type: None,
            })
        });
        // A refused HTTP body is diagnostic raw data, not inference content.
        // The wire layer also withholds non-2xx bodies from live token filters.
        let response_frames = if record
            .status
            .is_some_and(|status| !(200..300).contains(&status))
        {
            &[][..]
        } else if let Some(response) = &projected_frame {
            std::slice::from_ref(response)
        } else {
            inference_responses
        };
        // Any SSE-framed reply owes a terminal event: a clean EOF after
        // `response.created` stays unfinished so its candidate id never seeds
        // the next turn's continuation. The transport selects SSE only for
        // streaming requests (a non-streaming SSE body arrives as text and
        // breaks the chain), so the frame check guards SSE frames that reach here regardless of
        // request intent; streaming requests short-circuit it.
        let requires_responses_stream_terminal = observes_responses_lifecycle
            && (endpoint.streaming()
                || response_frames
                    .iter()
                    .any(|response| matches!(response, Response::Sse(_))));
        // A streaming fold already reduced every frame as it arrived; the
        // retained path replays the record's frames through the same reducer.
        let (mut state, was_streamed) = match streamed {
            Some(state) => (state, true),
            None => (ReduceState::new(requires_responses_stream_terminal), false),
        };
        if !was_streamed {
            let mut ctx = FrameContext {
                endpoint,
                binding,
                endpoint_id,
                uuid,
                obs,
                to_relative_ns: &to_relative_ns,
                first_token_released,
                on_first_token,
                start_ns: record.start_ns,
                // Complete JSON has body-receipt timing, not token-arrival timing.
                produces_tokens: endpoint.descriptor().produces_tokens && !captures_complete_chat,
                captures_turn,
                observes_responses_lifecycle,
                captures_spec_decode,
                store_requested,
                data_policy,
                secrets: &record.secret_values,
                chat_assembler: &mut *chat_assembler,
                projected_json: &mut projected_json,
            };
            for response in response_frames {
                absorb_frame(
                    &mut state,
                    &mut endpoint_metrics,
                    &mut ctx,
                    FrameRef::Response(response),
                )?;
            }
        }
        let ReduceState {
            frame_count: _,
            last_frame_ns: _,
            parsed_any,
            mut seen_content_frame,
            last_content_ns,
            mut parse_failed,
            response_error_observation,
            response_text,
            mut model_response,
            mut observed_usage,
            continuation_response_id,
            responses_stream_finished,
            responses_failure_observed,
            continuation_invalidated: _,
            responses_cancelled_observed,
            positive_output_usage_observed,
            spec_decode_stats,
            spec_decode_payload_count,
            decoded_responses,
            sglang_output_prefix: _,
            responses_text_parts: _,
            messages_usage: _,
        } = state;

        // A created id is only a candidate until the stream reaches a valid
        // terminal event. A clean EOF after created/content frames is a failed
        // generation and must not seed the next turn's continuation.
        let continuation_response_id = if responses_stream_finished {
            continuation_response_id
        } else {
            None
        };

        // Finalize canonical capture once, before terminal classification. A
        // provider's lifecycle/canonical failure cannot become successful metrics.
        let chat_capture = chat_assembler.take().map(|assembler| {
            let mut capture = assembler.finish_capture();
            capture.positive_output_usage_observed = positive_output_usage_observed;
            capture
        });
        let provider_capture_failed = endpoint_id != "chat"
            && chat_capture.as_ref().is_some_and(|capture| {
                matches!(
                    capture.failure,
                    Some(
                        DispatchFailure::MalformedStream
                            | DispatchFailure::StreamTruncated
                            | DispatchFailure::CaptureOverflow {
                                kind: CaptureOverflowKind::ResponseBytes
                                    | CaptureOverflowKind::Frames
                            }
                    )
                )
            });
        if endpoint_id != "chat"
            && chat_capture.as_ref().is_some_and(|capture| {
                capture.failure.is_none()
                    && capture
                        .message
                        .as_ref()
                        .is_some_and(|message| !message.tool_calls.is_empty())
            })
        {
            // A tool-only reply with {} arguments may have no text/argument
            // delta. Its validity is real; do not fabricate TTFT or ITL for it.
            seen_content_frame = true;
        }
        let provider_prompt_usage = observed_usage.prompt_tokens;
        if endpoint.descriptor().requires_raw_token_ids && !endpoint.use_server_token_count() {
            // Token-native client fallback must not replace provider usage or
            // fabricate missing fields under strict server-count authority.
            if observed_usage.prompt_tokens.is_none() {
                // Zero is retained as an original fact, not eligible fallback usage.
                observed_usage.prompt_tokens = sent_input_tokens
                    .lock()
                    .ok()
                    .and_then(|tokens| *tokens)
                    .filter(|tokens| *tokens > 0);
            }
            if observed_usage.completion_tokens.is_none() {
                observed_usage.completion_tokens =
                    model_response.output_token_ids.as_ref().map(Vec::len);
            }
            if observed_usage.total_tokens.is_none() {
                observed_usage.total_tokens = observed_usage
                    .prompt_tokens
                    .zip(observed_usage.completion_tokens)
                    .and_then(|(prompt, completion)| prompt.checked_add(completion));
            }
        }

        if captures_turn {
            let endpoint_record = EndpointRequestRecord {
                responses: decoded_responses,
            };
            match endpoint.build_assistant_turn(&endpoint_record) {
                Ok(Some(turn)) => {
                    // The singular projection feeds artifacts and response-ID
                    // chaining; the full ordered turn is what continuation
                    // replays, so a multi-item Responses turn is not collapsed
                    // to its first replay-safe item.
                    model_response.assistant_message = assistant_message(&turn);
                    model_response.assistant_raw_messages = turn.raw_messages;
                }
                Ok(None) => {}
                Err(error) => {
                    if data_policy.allow_content_diagnostics() {
                        tracing::warn!(
                            uuid = %uuid,
                            error = %record.secret_values.redact_text(&error.to_string()),
                            "endpoint assistant-message reconstruction failed"
                        );
                    } else {
                        tracing::warn!(
                            uuid = %uuid,
                            "restricted endpoint assistant-message reconstruction failed"
                        );
                    }
                    parse_failed = true;
                }
            }
        }

        // At this HTTP boundary Python returns post-send cancellation as
        // RequestCancellationError (499), not a cancelled credit. Every
        // returned error record therefore completes with an error; only
        // task/phase aborts settle as Canceled. WebSocket and gRPC cancellation
        // classifications are separate and are not changed here.
        let terminal = match record.error.as_ref() {
            Some(_) => ReplayTerminalStatus::Failed,
            None if responses_failure_observed || provider_capture_failed => {
                ReplayTerminalStatus::Failed
            }
            // A one-token priming request is answered even without content:
            // a reasoning parser may hold its one token back (oracle
            // `ParsedResponseRecord.asked_for_one_token`), so its contentless
            // 2xx is neither an invalid inference result nor a warmup failure.
            None if record
                .status
                .is_some_and(|status| (200..300).contains(&status))
                && (seen_content_frame || asks_for_one_token)
                && !parse_failed =>
            {
                if responses_stream_finished {
                    ReplayTerminalStatus::Completed
                } else {
                    ReplayTerminalStatus::Failed
                }
            }
            None => ReplayTerminalStatus::Failed,
        };
        // Retained input/usage can survive transport failures or be synthesized
        // for token-native endpoints. Only content-validation failure authorizes
        // the separate error-input measurement; cancelled Responses policy stays
        // unchanged while its usage remains ineligible here.
        if terminal == ReplayTerminalStatus::Failed
            && record.error.is_none()
            && record
                .status
                .is_some_and(|status| (200..300).contains(&status))
            && parsed_any
            && !parse_failed
            && !seen_content_frame
            && !responses_failure_observed
            && !responses_cancelled_observed
            && responses_stream_finished
        {
            observed_usage.server_error_input = provider_prompt_usage;
        }
        let provider_origin =
            ordinary_provider_origin(record, terminal, seen_content_frame, parsed_any);
        // A contentless 2xx is a per-request failure with no transport error,
        // so it must not fall back to the generic native-transport message.
        // Python AIPerf applies its record-level classifier to every
        // endpoint: a rankings or image-retrieval parse returns None for a
        // missing/empty collection, the parsed record then has no
        // `content_responses`, and `create_error_from_invalid` assigns an
        // `InvalidInferenceResultError` to the record. The
        // rankings dialects and `image_retrieval` therefore join the scope
        // below; `kserve_v2_rankings` is native-only but follows the same
        // product rule. `image_generation` joins for the same reason: a
        // generation reply its fail-closed parser rejects, or a non-object or
        // empty body the parser maps to `None`, has no content response and
        // must carry this record error. Accepted zero-image replies still parse
        // to `ResponseData::Images` and never reach this gate. Embeddings stay
        // out of scope.
        // `ResponseData::Rankings` and `ResponseData::ImageRetrieval` classify
        // as `FrameKind::Metadata`, so `seen_content_frame` is already true for
        // every successful response of these dialects and this gate cannot fire
        // on one.
        // Raw/template parse misses carry native stage wording.
        // A stream that delivered some content, a reconstruction failure after
        // content, and a capture-budget abort keep their existing classifications.
        // Computed before `absorb_transport_error` and attached by the caller
        // afterwards, so metadata absorption and typed capture observe only
        // the transport's own error state.
        let invalid_result_error = if provider_capture_failed && record.error.is_none() {
            // Name the capture's actual failure: a clean-EOF truncation is an
            // upstream event (every received frame was well-formed), a
            // malformed frame is a provider protocol violation, and an
            // overflow is the bounded envelope doing its job. One vague
            // "bounded canonical capture" message conflated all three and
            // misdirected operators toward the capture layer. No
            // provider-supplied strings are echoed; the captured-frame count
            // is the honest evidence of how far the stream progressed.
            let failure = chat_capture.as_ref().and_then(|capture| capture.failure);
            let message = match failure {
                Some(DispatchFailure::StreamTruncated) => format!(
                    "provider stream ended before its terminal lifecycle event \
                     (clean end-of-stream after {} captured frames); the partial \
                     response was not accepted",
                    record.observed_response_count()
                ),
                Some(DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::ResponseBytes,
                }) => "provider stream exceeded the bounded canonical capture \
                       response-byte envelope"
                    .to_owned(),
                Some(DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::Frames,
                }) => "provider stream exceeded the bounded canonical capture \
                       frame envelope"
                    .to_owned(),
                _ => "provider stream frame failed canonical capture validation".to_owned(),
            };
            Some(ErrorDetails::sse(message))
        } else {
            (terminal == ReplayTerminalStatus::Failed
                && record.error.is_none()
                && !seen_content_frame
                && record
                    .status
                    .is_some_and(|status| (200..300).contains(&status))
                && matches!(
                    endpoint_id,
                    "chat"
                        | "completions"
                        | "responses"
                        | "raw"
                        | "template"
                        | "nim_rankings"
                        | "cohere_rankings"
                        | "hf_tei_rankings"
                        | "kserve_v2_rankings"
                        | "image_retrieval"
                        | "image_generation"
                ))
            .then(|| {
                if matches!(endpoint_id, "raw" | "template") {
                    // Preserve the failed content stage independently of raw capture;
                    // do not serialize Python exception representations for this path.
                    ErrorDetails::content_parse_miss()
                } else {
                    let mut error =
                        ErrorDetails::invalid_inference_result(record.observed_response_count());
                    if response_error_observation.is_some() {
                        error.response_observation = response_error_observation;
                    }
                    error
                }
            })
        };
        let end_ns = record.end_ns.unwrap_or_else(|| self.clock.now_ns());
        absorb_transport_error(
            record.error.as_ref(),
            terminal,
            record.status,
            &mut model_response,
        );
        if data_policy.allow_content_diagnostics() {
            // The URL can carry userinfo; redact it even on this debug-only
            // line (the oracle also logs it at debug — this is deliberately
            // stricter, and keeps the no-credential-bytes-in-logs claim true
            // at every verbosity).
            let redacted_url = aiperf_core::model::exchange::redact::redact_url(request_url);
            tracing::debug!(
                uuid = %uuid,
                endpoint = endpoint.descriptor().id,
                url = %redacted_url,
                status = ?record.status,
                responses = record.observed_response_count(),
                error = ?record.error.clone().map(|error| error.redact_secrets(&record.secret_values).into_redacted()),
                invalid_result = invalid_result_error.is_some(),
                parsed_any,
                seen_content_frame,
                parse_failed,
                terminal = ?terminal,
                source = source.as_str(),
                "classified endpoint dispatch"
            );
        } else {
            tracing::debug!(
                uuid = %uuid,
                endpoint = endpoint.descriptor().id,
                status = ?record.status,
                responses = record.observed_response_count(),
                parsed_any,
                seen_content_frame,
                parse_failed,
                terminal = ?terminal,
                source = source.as_str(),
                "classified restricted endpoint dispatch"
            );
        }
        obs.on_usage(uuid, observed_usage);
        if let Some(payload) = spec_decode_stats {
            self.report_spec_decode_stats(
                obs,
                uuid,
                endpoint_id,
                payload,
                (
                    sent.extracted()
                        .is_none_or(|inputs| inputs.num_choices == 1)
                        && spec_decode_payload_count == 1,
                    observed_usage
                        .completion_tokens
                        .and_then(|value| u64::try_from(value).ok()),
                ),
                &record.secret_values,
            );
        }
        // Read the ORCA report here, while the record still holds its response
        // headers: `enforce_turn_data_policy` may clear them before return.
        if let Some(value) = record.response_headers.get(ORCA_LOAD_HEADER) {
            match parse_orca_load_report(value) {
                Ok(report) => {
                    obs.on_load_report(uuid, &redact_load_report(report, &record.secret_values))
                }
                Err(error) => tracing::debug!(
                    uuid = %uuid,
                    endpoint = endpoint.descriptor().id,
                    error = %record.secret_values.redact_text(&error.to_string()),
                    "ignoring malformed endpoint-load-metrics header"
                ),
            }
        }
        obs.on_endpoint_metrics(uuid, endpoint_metrics);
        #[cfg(test)]
        REDUCTION_SOURCES.with(|sources| sources.borrow_mut().push(source));
        Ok(ReducedRecord {
            end_ns,
            chat_capture,
            terminal,
            last_content_ns,
            response_text,
            model_response,
            observed_usage,
            continuation_response_id,
            provider_origin,
            invalid_result_error,
        })
    }

    /// Normalizes and reports the speculative-decoding statistics one chat or
    /// completions record carried. Outlined and never inlined: this cold block's
    /// locals otherwise enlarge the unoptimized stack frame of the generic record
    /// reduction, which sits beneath every dispatch future.
    #[inline(never)]
    fn report_spec_decode_stats(
        &self,
        obs: &dyn RequestObserver,
        uuid: uuid::Uuid,
        endpoint_id: &str,
        payload: Value,
        attribution: (bool, Option<u64>),
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
    ) {
        let (is_attributable, completion_tokens) = attribution;
        let normalized = if !is_attributable {
            tracing::debug!(
                uuid = %uuid, endpoint = endpoint_id,
                "ignoring multi-choice or multi-payload speculative-decoding statistics"
            );
            None
        } else {
            match detect_spec_decode_engine(&payload) {
                Ok(Some(SpecDecodeEngine::Vllm)) => {
                    Some(parse_vllm_spec_decode_stats(payload, completion_tokens))
                }
                Ok(Some(SpecDecodeEngine::TensorRtLlm)) => {
                    Some(parse_trtllm_spec_decode_stats(payload, completion_tokens))
                }
                Ok(Some(SpecDecodeEngine::Sglang)) => {
                    Some(parse_sglang_spec_decode_stats(payload, completion_tokens))
                }
                Ok(None) => {
                    tracing::debug!(uuid = %uuid, endpoint = endpoint_id, "speculative-decoding payload claimed by no adapter");
                    None
                }
                Err(_) => {
                    if !self.spec_decode_ambiguity_warned.replace(true) {
                        tracing::warn!(
                            uuid = %uuid, endpoint = endpoint_id,
                            "multiple adapters claim speculative-decoding payload; dropping statistics"
                        );
                    }
                    tracing::debug!(uuid = %uuid, endpoint = endpoint_id, "ignoring ambiguous speculative-decoding statistics");
                    None
                }
            }
        };
        match normalized {
            None => {}
            Some(result) => match result {
                Ok(acceptance) if acceptance.num_spec_steps == 0 => {
                    tracing::debug!(uuid = %uuid, engine = %acceptance.engine, "Dropping zero-step {} spec-decode record", acceptance.engine);
                    obs.on_spec_decode_zero_step(uuid);
                }
                Ok(acceptance) => obs.on_spec_decode_acceptance(uuid, &acceptance),
                Err(error) => tracing::warn!(
                    uuid = %uuid,
                    endpoint = endpoint_id,
                    error = %secrets.redact_text(&error.to_string()),
                    "ignoring malformed speculative-decoding statistics"
                ),
            },
        }
    }

    /// Replays one record the transparent model listener captured through the
    /// client plane's measured dispatch path.
    ///
    /// The caller registers and completes native measurement. Reduction shares
    /// live HTTP endpoint semantics, freezes the record's original terminal,
    /// and moves report-only payloads into the caller-owned slot. Replay never
    /// commits continuation state or reconstructs an assistant turn.
    ///
    /// This is the recorded-agent replay entry point: the phase plane owns
    /// replay orchestration and calls it with a
    /// [`RecordReplayRequest`] built from a spooled exchange.
    pub async fn replay_record(
        &self,
        observer: &dyn RequestObserver,
        request: RecordReplayRequest<'_>,
        input_length: usize,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        // Refuse an unreplayable request before the measurement wrapper
        // registers the call, so a refusal leaves no record behind.
        let endpoint = self.replay_endpoint(request.endpoint)?;
        let end_ns = request
            .record
            .end_ns
            .ok_or_else(|| anyhow::anyhow!("a replayed listener record has no terminal instant"))?;
        self.replay_collected_record(request, endpoint, end_ns, observer, input_length, report)
            .await
    }

    fn replay_endpoint(
        &self,
        reference: &PreparedEndpointReference,
    ) -> Result<Arc<dyn PreparedEndpoint>> {
        let table = self.prepared_endpoints.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "listener replay received prepared endpoint key {} without a prepared table",
                reference.key.index()
            )
        })?;
        let endpoint = table.get_shared(reference.key)?;
        anyhow::ensure!(
            endpoint.descriptor().id == reference.endpoint_id.as_str(),
            "prepared endpoint key {} resolved to {:?}, expected {:?}",
            reference.key.index(),
            endpoint.descriptor().id,
            reference.endpoint_id.as_str()
        );
        Ok(endpoint)
    }

    async fn replay_collected_record(
        &self,
        request: RecordReplayRequest<'_>,
        endpoint: Arc<dyn PreparedEndpoint>,
        end_ns: i64,
        observer: &dyn RequestObserver,
        input_length: usize,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        report.data_policy = Some(TurnDataPolicy::ordinary());
        report.prepared_endpoint = Some(request.endpoint.clone());
        let _ = report.arm_native_observations();
        let _ = report.begin_response_capture();
        let RecordReplayRequest {
            uuid,
            endpoint: _,
            model,
            request_body,
            request_path,
            mut record,
        } = request;
        let adapter = WorkerPreparedEndpointAdapter(endpoint);
        let binding =
            MetadataHttpEndpointBinding::from_prepared(adapter.0.as_ref(), &self.base_urls, model)
                .with_prefer_default_base_urls(self.prefer_default_base_urls);
        observer.on_admit(uuid, self.relative_ns(record.start_ns), 0);
        let first_token_released = Cell::new(false);
        let mut chat_assembler = None;
        if self.token_accounting.is_some() {
            // Listener replay is already terminal and supplies a borrowed spool
            // slice. Output-only accounting still needs a pending report, but
            // must not copy a body that its input policy cannot consume.
            let input_body = if adapter.descriptor().tokenizes_input
                || adapter.descriptor().requires_raw_token_ids
            {
                Bytes::copy_from_slice(request_body.unwrap_or_default())
            } else {
                Bytes::new()
            };
            self.prepare_canonical_input(
                uuid,
                input_length,
                input_body.into(),
                &adapter,
                model,
                report,
            );
        }
        normalize_retained_text(&mut record);
        if record
            .inference_responses()
            .is_some_and(|frames| !frames.is_empty())
        {
            let _ = report.mark_response_produced();
        }
        let _ = report.begin_native_observations();
        let reduced = self.reduce_collected_record(
            RecordReduction {
                projected_json: None,
                uuid,
                input_length,
                // The live path counts images and input tokens from the wire
                // body it sent; replay counts them from the body the listener
                // forwarded, the same way.
                sent_body: CanonicalSentBody::Bytes(request_body.unwrap_or_default()),
                image_count_known: false,
                endpoint: &adapter,
                binding: &binding,
                observer,
                first_token_released: &first_token_released,
                on_first_token: &|_| {},
                data_policy: TurnDataPolicy::ordinary(),
                captures_turn: false,
                asks_for_one_token: false,
                chat_assembler: &mut chat_assembler,
                store_requested: false,
                endpoint_metrics: ObservedEndpointMetrics::default(),
                streamed: None,
                request_url: request_path,
                source: RecordSource::ListenerReplay,
            },
            &record,
        );
        let reduced = match reduced {
            Ok(reduced) => {
                let _ = report.finish_native_observations();
                reduced
            }
            Err(error) => {
                let diagnostic = record
                    .error
                    .clone()
                    .unwrap_or_else(|| ErrorDetails::other(error.to_string()));
                if let Some(settlement) = self.observe_failed_reduction(observer, uuid, &record) {
                    let _ = report.freeze_settlement(settlement);
                }
                let _ = report.freeze_control(Some(&diagnostic));
                report.error_details = Some(
                    diagnostic
                        .redact_secrets(&record.secret_values)
                        .into_redacted(),
                );
                report.native_response = Some(NativeResponseMetadata {
                    start_ns: Some(record.start_ns),
                    end_ns: Some(end_ns),
                    http: http_trace(&record),
                    cancellation_ns: record.cancellation_ns,
                    ..Default::default()
                });
                let _ = report.capture_exchange(RawRequestExchange {
                    request_payload: Bytes::new(),
                    record,
                });
                return Err(error);
            }
        };
        let ReducedRecord {
            end_ns: _,
            chat_capture: _,
            terminal,
            last_content_ns,
            mut response_text,
            mut model_response,
            observed_usage,
            continuation_response_id: _,
            provider_origin,
            invalid_result_error,
        } = reduced;

        let to_u64 = |value: Option<usize>| value.and_then(|value| u64::try_from(value).ok());
        // Attach the record-level invalid-result classification;
        // the reduction above already observed the transport's own error
        // state, so a replayed 2xx no-content exchange keeps the same
        // per-request detail a live one carries.
        if record.error.is_none()
            && let Some(error) = invalid_result_error
        {
            record.error = Some(error);
        }
        observer.on_operation_settled(
            uuid,
            terminal,
            self.relative_ns(record.start_ns),
            self.relative_ns(end_ns),
        );
        let _ = report.freeze_settlement(OperationSettlement {
            terminal,
            at_ns: self.relative_ns(end_ns),
        });
        let _ = report.freeze_control(record.error.as_ref());
        observer.on_response_settled(uuid);
        if let RequestTokenCounts::Pending(counts) = &mut report.counts
            && let Err(error) = counts.set_response(&model_response)
        {
            report.latch_report_error(
                aiperf_core::request_execution::dispatch::RequestReportError::TokenCounts(error),
            );
        }
        response_text = record.secret_values.redact_text(&response_text);
        model_response.content = model_response
            .content
            .take()
            .map(|text| record.secret_values.redact_text(&text));
        model_response.reasoning = model_response
            .reasoning
            .take()
            .map(|text| record.secret_values.redact_text(&text));
        model_response.error_message = model_response
            .error_message
            .take()
            .map(|text| record.secret_values.redact_text(&text));
        report.native_response = Some(NativeResponseMetadata {
            start_ns: Some(record.start_ns),
            end_ns: Some(end_ns),
            last_content_ns,
            prompt_tokens: to_u64(observed_usage.prompt_tokens),
            completion_tokens: to_u64(observed_usage.completion_tokens),
            http: http_trace(&record),
            trace_data: self
                .trace_export
                .then(|| rich_trace(&record, TurnDataPolicy::ordinary()))
                .flatten(),
            cancellation_ns: record.cancellation_ns,
        });
        report.error_details = record.error.clone().map(|mut error| {
            error.message = record.secret_values.redact_text(&error.message);
            error
        });
        if report.demand.response_capture {
            // Reports retain the singular projection. Move the ordered turn
            // out of the report-only clone, then restore it for continuation.
            let assistant_raw_messages = model_response.assistant_raw_messages.take();
            let _ = report.capture_response(ReportResponseCapture {
                flat_response_text: response_text.clone(),
                model_response: model_response.clone(),
            });
            model_response.assistant_raw_messages = assistant_raw_messages;
        }
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::from_record(
                    &record,
                ),
            start_ns: record.start_ns,
            end_ns,
            last_content_ns,
            terminal,
            response_text,
            model_response,
            chat_capture: None,
            prompt_tokens: to_u64(observed_usage.prompt_tokens),
            completion_tokens: to_u64(observed_usage.completion_tokens),
            http: http_trace(&record),
        };
        if report.demand.raw_exchange {
            let _ = report.capture_exchange(RawRequestExchange {
                request_payload: Bytes::new(),
                record,
            });
        }
        Ok(DispatchResult {
            grpc_commit: None,
            outcome,
            provider_origin,
        })
    }
}

/// Whether a decoded frame is the request's first meaningful output frame.
///
/// One owner for the first-token predicate: the ordinary synchronous
/// `observe_first` closure, the response-observer `EndpointResponseFilter`, and
/// the test mirror all read this, so a change to the rule cannot leave one
/// live path latching later than another.
///
/// A token-bearing frame qualifies. Under the chat `allow_empty_content`
/// opt-in an explicitly empty chat content/reasoning frame also qualifies: it
/// carries no tokens but anchors TTFT at the server-observed boundary, so the
/// live first-token signals must fire on it rather than on the first real
/// token.
fn is_first_token_frame<A: RuntimeEndpointAdapter + ?Sized>(
    endpoint: &A,
    parsed: &ParsedResponse,
) -> bool {
    parsed.data.as_ref().is_some_and(|data| {
        endpoint.descriptor().produces_tokens
            && (data.has_token_output()
                || (endpoint.descriptor().id == "chat"
                    && endpoint.allow_empty_content()
                    && data.is_explicit_empty_content()))
    })
}

#[cfg(test)]
fn meaningful_endpoint_response<A: RuntimeEndpointAdapter + ?Sized>(
    endpoint: &A,
    response: &ServerResponse,
) -> bool {
    parse_endpoint_response(endpoint, response)
        .ok()
        .flatten()
        .is_some_and(|parsed| is_first_token_frame(endpoint, &parsed))
}

fn parse_endpoint_response<A: RuntimeEndpointAdapter + ?Sized>(
    endpoint: &A,
    response: &ServerResponse,
) -> EndpointResult<Option<ParsedResponse>> {
    let parsed = endpoint.parse_response(response)?;
    let defaults_complete_chat = endpoint.descriptor().id == "chat"
        && !endpoint.streaming()
        && response.json.as_ref().is_some_and(|value| {
            value
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|choices| choices.first())
                .is_some_and(|choice| choice.get("message").is_some())
        });
    let objectless_chat_envelope = endpoint.descriptor().id == "chat"
        && response
            .json
            .as_ref()
            .and_then(Value::as_object)
            .is_some_and(|object| {
                object.get("object").is_none_or(Value::is_null) && object.contains_key("choices")
            });
    if !defaults_complete_chat
        && !objectless_chat_envelope
        && (parsed.is_some() || endpoint.descriptor().id != "chat")
    {
        return Ok(parsed);
    }
    let Some(mut object) = response.json.as_ref().and_then(Value::as_object).cloned() else {
        return Ok(None);
    };
    if (object.get("object").is_some_and(|value| !value.is_null()) && !defaults_complete_chat)
        || !object.contains_key("choices")
    {
        return Ok(parsed);
    }

    // Accept the established OpenAI-compatible `choices` envelope when `object`
    // is absent or null, while keeping the endpoint adapter source-strict. Run
    // the shim even when usage made the strict parse meaningful: that metadata
    // must not suppress a delta the typed path accepts from the same body.
    //
    // The synthesized discriminator is recorded before it is written so the
    // chat `allow_empty_content` opt-in can preserve the original provenance:
    // the oracle gates that opt-in on the literal `chat.completion.chunk`
    // object, and the typed fast path applies the same guard, so a body without
    // a literal discriminator must not anchor the timeline on an empty delta.
    let synthesized_discriminator = object.get("object").is_none_or(Value::is_null);
    object.insert(
        "object".into(),
        Value::String(
            if endpoint.streaming() {
                "chat.completion.chunk"
            } else {
                "chat.completion"
            }
            .into(),
        ),
    );
    let reparsed = endpoint.parse_response(&ServerResponse {
        perf_ns: response.perf_ns,
        json: Some(Value::Object(object)),
        raw: response.raw.clone(),
    })?;
    if synthesized_discriminator
        && let Some(parsed) = reparsed.as_ref()
        && parsed.data.as_ref().is_some_and(
            aiperf_core::model::exchange::endpoint_models::ResponseData::is_explicit_empty_content,
        )
    {
        // An empty-content-only frame the shim admitted is declined entirely,
        // exactly as the typed fast path declines it. If the body also carried
        // usage or echoed token IDs, those facts are kept and only the
        // synthesized empty content is dropped.
        if parsed.usage.is_none()
            && parsed.output_token_ids.is_none()
            && parsed.prompt_token_ids.is_none()
        {
            return Ok(None);
        }
        let mut parsed = reparsed;
        if let Some(parsed) = parsed.as_mut() {
            parsed.data = None;
        }
        return Ok(parsed);
    }
    Ok(reparsed)
}

fn http_content_frame_kind(
    endpoint_id: &str,
    parsed: &ParsedResponse,
    kind: FrameKind,
) -> FrameKind {
    // Shared reduction retains diagnostic echoes; these HTTP dialects require
    // actual response data for content timing and successful inference.
    if matches!(endpoint_id, "chat" | "completions") && parsed.data.is_none() {
        FrameKind::Null
    } else {
        kind
    }
}

fn responses_stream_finished_event(value: &Value) -> bool {
    matches!(
        value.get("type").and_then(Value::as_str),
        Some("response.completed" | "response.incomplete")
    )
}

fn responses_store_requested(body: &Bytes) -> bool {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| value.get("store").cloned())
        .is_some_and(|value| responses_store_truthy(&value))
}

fn responses_response_source(value: &Value) -> &Value {
    value
        .get("response")
        .filter(|response| response.is_object())
        .unwrap_or(value)
}

fn responses_response_indicates_failure(value: &Value) -> bool {
    let event_type = value.get("type").and_then(Value::as_str);
    if matches!(
        event_type,
        Some("response.failed" | "response.error" | "error")
    ) {
        return true;
    }
    let source = responses_response_source(value);
    match event_type {
        // Streaming lifecycle events such as `response.created` carry the
        // in-progress status before the terminal event.
        Some("response.completed") => !matches!(
            source.get("status").and_then(Value::as_str),
            Some("completed" | "incomplete") | None
        ),
        Some("response.incomplete") => !matches!(
            source.get("status").and_then(Value::as_str),
            Some("incomplete") | None
        ),
        Some(_) => false,
        // Incomplete is a finished generation (for example a length cap),
        // not a provider failure. Missing and progress statuses retain their
        // established interpretation on non-streaming status surfaces.
        None => source.get("status").and_then(Value::as_str) == Some("failed"),
    }
}

fn responses_continuation_invalidated(value: &Value) -> bool {
    responses_response_indicates_failure(value)
        || value.get("type").and_then(Value::as_str) == Some("response.incomplete")
        || matches!(
            responses_response_source(value)
                .get("status")
                .and_then(Value::as_str),
            Some("failed" | "incomplete")
        )
}

fn responses_continuation_response_id(value: &Value, store_requested: bool) -> Option<&str> {
    if responses_response_indicates_failure(value) {
        return None;
    }
    let event_type = value.get("type").and_then(Value::as_str);
    if event_type
        .is_some_and(|event_type| !matches!(event_type, "response.created" | "response.completed"))
    {
        return None;
    }
    let source = responses_response_source(value);
    // Incomplete output can count as a successful generation without being
    // eligible to parent a subsequent turn. Keep the aborted-id boundary.
    if matches!(
        source.get("status").and_then(Value::as_str),
        Some("failed" | "incomplete")
    ) {
        return None;
    }
    (store_requested || source.get("store").is_some_and(responses_store_truthy))
        .then_some(source.get("id").and_then(Value::as_str))
        .flatten()
        .filter(|response_id| !response_id.is_empty())
}

fn responses_store_truthy(value: &Value) -> bool {
    match value {
        Value::Bool(value) => *value,
        Value::String(value) => value.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn normalize_retained_text(record: &mut RequestRecord) {
    for frame in &mut record.responses {
        if let Response::Text(response) = frame
            && response.text.is_empty()
            && !response.body.is_empty()
        {
            response.text = String::from_utf8_lossy(&response.body).into_owned();
        }
    }
}

/// Build the retained rich trace for the `records.jsonl` `trace_data`
/// projection. `None` when the record carries no transport trace.
///
/// Headers are redacted here, before the value can reach the observer, the
/// wire, or any artifact; the capture-site redaction in the transport already
/// covers the same names, so this pass is idempotent belt-and-braces on the
/// artifact boundary. Restricted-transient turns retain no headers at all.
/// Timestamps remain in the raw clock domain; the observer rebases them.
pub(super) fn rich_trace(
    record: &RequestRecord,
    data_policy: TurnDataPolicy,
) -> Option<Box<RichTraceData>> {
    let mut trace = record.trace.clone()?;
    trace.response_reason =
        trace.response_reason.map(|reason| {
            record.secret_values.redact_text(
                &aiperf_core::model::exchange::redact::redact_diagnostic(&reason),
            )
        });
    let retain_headers = data_policy.retain_raw_exchange();
    let redact = |headers| {
        redact_header_map(headers)
            .into_iter()
            .map(|(name, value)| (name, record.secret_values.redact_text(&value)))
            .collect()
    };
    Some(Box::new(RichTraceData {
        trace,
        request_headers: retain_headers.then(|| redact(&record.request_headers)),
        response_headers: retain_headers.then(|| redact(&record.response_headers)),
    }))
}

pub(super) fn http_trace(record: &RequestRecord) -> RequestTrace {
    let mut http = record
        .trace
        .as_ref()
        .map_or_else(RequestTrace::default, |trace| RequestTrace {
            blocked_ns: trace.blocked(),
            dns_lookup_ns: trace.dns_lookup(),
            connecting_ns: trace.connecting(),
            sending_ns: trace.sending(),
            waiting_ns: trace.waiting(),
            receiving_ns: trace.receiving(),
            duration_ns: trace.duration(),
            connection_reused: Some(trace.connection_reused_ns.is_some()),
            data_sent_bytes: Some(trace.request_bytes_total),
            data_received_bytes: Some(trace.response_bytes_total),
            chunks_sent: Some(u64::from(trace.request_chunks_count)),
            chunks_received: Some(u64::from(trace.response_chunks_count)),
            ..RequestTrace::default()
        });
    // Python stamps `recv_start_perf_ns` only after 2xx headers;
    // the wire client stamps every status.
    let success_status = record
        .status
        .is_some_and(|status| (200..300).contains(&status));
    http.stream_setup_ns = record
        .recv_start_ns
        .filter(|_| success_status)
        .map(|receive_start| receive_start.saturating_sub(record.start_ns));
    // Every raw response message counts, content or not (usage-only chunks,
    // `[DONE]`): Python's `record.responses[-1].perf_ns`, read before parsing.
    // Python never records a non-2xx body as a response, so a drained error
    // body ends at the transport terminal instead.
    http.last_response_ns = record
        .responses
        .last()
        .map(|response| response.perf_ns())
        .or(record.folded_last_response_ns)
        .filter(|_| success_status)
        .map(|ns| ns.saturating_sub(record.start_ns));
    // e4bb returns a normally drained non-2xx before stamping its terminal end.
    // Read/limit failures and unread redirect hops are not that return path:
    // status alone cannot distinguish them. The wire client marks a drained
    // error body's connection reusable even when the server closes it.
    let drained_http_error = record
        .status
        .is_some_and(|status| !(200..300).contains(&status))
        && record.reusable_connection
        && record
            .error
            .as_ref()
            .is_some_and(|error| error.kind == ErrorKind::Http);
    http.agentx_metadata_end_offset_ns = Some(http.last_response_ns.unwrap_or_else(|| {
        if drained_http_error {
            0
        } else {
            record
                .end_ns
                .map(|end| end.saturating_sub(record.start_ns))
                .unwrap_or(0)
        }
    }));
    http
}

#[cfg(test)]
thread_local! {
    /// Dispatches on this thread that skipped this gate's eager pre-send body
    /// decode because the compiled request program already established every
    /// fact the decode exists to read (the wire image count, and for
    /// chat/completions the requested sequence count `n`).
    ///
    /// Parsing anyway yields the same `num_images` and the same single-choice
    /// attribution, so the skip is invisible to every artifact and to every
    /// metric: a build that lost it would export byte-identical output and only
    /// pay a second `serde_json` deserialize of a possibly multi-MB body on
    /// each timed dispatch. Client accounting now retains byte views without a
    /// pre-send decode, but capture validation may still decode independently.
    /// This counter observes only this dispatch-facts gate. Without a count
    /// there is no signal that the fast path is still taken.
    ///
    /// Thread-local rather than a global counter so concurrently running tests
    /// cannot perturb each other's reading.
    static BODY_PARSE_SKIPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };

    /// Dispatches on this thread that ran this gate's eager pre-send body
    /// decode.
    ///
    /// The complement of [`BODY_PARSE_SKIPS`], and the stronger assertion: a
    /// test that asserts only the skip count can pass on a build where the
    /// decode also ran. Asserting this one is zero says this gate's decode did
    /// not run; it does not say the body was never decoded, because client
    /// tokenizer accounting (the default) decodes it before send.
    static EAGER_BODY_DECODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests;
