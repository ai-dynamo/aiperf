// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SDK-safe request a transport plugin receives.
//!
//! [`TransportRequest`] is the projection of the runtime's `Request` that carries
//! no runtime type. It exists so a transport crate can be compiled against
//! the exchange vocabulary + this SDK alone: the runtime's `Request` reaches
//! the dataset segment arena through its body, and a plugin holding one would
//! pull the whole dataset plane into the measured ABI closure.
//!
//! Every field here is owned and `Send + Sync`, because an owned request is what
//! crosses the coordinator-to-worker hop under `workers > 1`.

use crate::model::exchange::headers::HeaderList;
use std::fmt;
use std::sync::Arc;

use crate::model::exchange::endpoint::PreparedWsOperation;
use bytes::Bytes;
use serde_json::Value;
use uuid::Uuid;

use crate::model::exchange::transport::body_plan::TransportBodyPlan;

/// The request body, in whichever form the dataset seam produced.
///
/// The runtime's `RequestBody` has a fourth, handle-bearing plan form; lowering
/// resolves it before dispatch, so it is not representable here.
#[derive(Clone, Debug, PartialEq)]
pub enum TransportBody {
    /// Assembled wire bytes. Every JSON-over-HTTP transport, every raw-payload
    /// replay, dry-run, and the distributed request fan-out see only this.
    Wire(Bytes),
    /// Immutable wire slices retained by an opaque pin, without exposing store types.
    Views(crate::model::exchange::transport::body_views::PinnedBody),
    /// A store-free field program, for a transport that consumes structure
    /// rather than bytes (gRPC KServe/Riva, multipart form endpoints).
    Plan(Arc<TransportBodyPlan>),
    /// Complete application messages consumed only by the WebSocket transport.
    /// Boundary-owned and store-free by construction.
    WebSocket(Arc<PreparedWsOperation>),
    /// A decoded body from a caller that never had a plan (accuracy benchmarks,
    /// the skeleton workload). Boxed to keep the enum small: a
    /// `serde_json::Value` is several times the size of a `Bytes`.
    Value(Box<Value>),
}

/// How the record-collecting dispatch path retains a turn's assistant response.
///
/// `Auto` reconstructs an assistant turn when the turn is not the session's
/// final turn and the endpoint supports reconstruction. `TextOnly` requests
/// only the flat execution response, while `ChatMessage` retains a bounded
/// complete tool-calling reply. Reporting and content-retention authority are
/// independent of this runtime-only consumer demand.
/// The enum lives beside [`TransportRequest`] because the request carries it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponseCapture {
    /// The endpoint-driven default retention policy.
    #[default]
    Auto,
    /// Flat execution text without assistant-turn reconstruction or typed chat capture.
    /// Ordinary report counts and restricted-content privacy barriers are unchanged.
    TextOnly,
    /// Bounded typed capture of a streamed chat reply, including on a final turn.
    ChatMessage {
        /// Allocation envelope for retained SSE records and typed assembly, independently.
        max_response_bytes: std::num::NonZeroU32,
        /// Per-response typed allocation envelope, including slots and output capacity.
        max_retained_bytes: std::num::NonZeroU32,
        /// Explicit requested tool-count limit; absent means allocation-bound only.
        max_tool_calls: Option<std::num::NonZeroU32>,
    },
}

const _: () = assert!(std::mem::size_of::<ResponseCapture>() <= 16);

impl ResponseCapture {
    /// Typed capture with explicit raw and retained envelopes, independent of tokens.
    pub const fn chat_message(
        max_response_bytes: std::num::NonZeroU32,
        max_retained_bytes: std::num::NonZeroU32,
        max_tool_calls: Option<std::num::NonZeroU32>,
    ) -> Self {
        Self::ChatMessage {
            max_response_bytes,
            max_retained_bytes,
            max_tool_calls,
        }
    }
}

/// A transport-neutral inference request.
#[derive(Clone)]
pub struct TransportRequest {
    /// Stable per-request identifier correlating every observer event.
    pub uuid: Uuid,
    /// Prompt length in tokens, for measurement accounting.
    pub input_length: usize,
    /// Maximum number of output tokens to request.
    pub max_output_tokens: usize,
    /// Prompt text placed on the wire.
    pub prompt_text: Option<String>,
    /// The request body. Absent for a synthetic request that carries only
    /// `prompt_text` and lets the transport build a body from the shared
    /// chat builder.
    pub body: Option<TransportBody>,
    /// Per-request headers supplied by the dataset/endpoint seam.
    pub headers: HeaderList,
    /// Per-request URL query parameters supplied by the dataset/endpoint seam.
    pub parameters: crate::model::exchange::query::QueryParams,
    /// Endpoint path selected by the request formatter. An absolute URL is also
    /// accepted, for a turn-specific target.
    pub endpoint_path: Option<String>,
    /// Whether the response uses server-sent events.
    pub streaming: bool,
    /// Session correlation id forwarded to the transport.
    pub x_correlation_id: Option<String>,
    /// Whether this request is the final turn of its correlated session.
    ///
    /// Load-bearing for sticky routing: without it the affinity map grows one
    /// entry per session for the lifetime of the run and never reclaims them.
    pub is_final_turn: bool,
    /// Response retention policy the record-collecting dispatch path applies.
    pub response_capture: ResponseCapture,
    /// Fixed cancellation delay armed at transport send-complete.
    pub cancel_after_ns: Option<i64>,
    /// Effective endpoint index for this request.
    pub url_index: Option<u32>,
    /// Wire image count known from composition, when trustworthy without
    /// re-parsing the body. `None` means the dispatch path derives `num_images`
    /// by parsing the serialized body (raw payloads, history-accumulating turns).
    pub image_count: Option<u32>,
    /// Recorded response latency (`api_time`) in nanoseconds, lowered from a
    /// recorded trace. Consumed only by the `dry_run` transport under the
    /// `recorded` latency model; `None` on every non-recorded path.
    pub recorded_api_time_ns: Option<i64>,
    /// Recorded time-to-first-token in nanoseconds, when the trace supplies it.
    /// Splits the recorded `api_time` into TTFT plus generated-token span;
    /// `None` falls back to an even split.
    pub recorded_ttft_ns: Option<i64>,
}

impl fmt::Debug for TransportRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TransportRequest")
            .field("uuid", &self.uuid)
            .field("input_length", &self.input_length)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("has_prompt_text", &self.prompt_text.is_some())
            // Summarized, never rendered: a multimodal body runs to megabytes and
            // this `Debug` is reached from tracing.
            .field(
                "body",
                &self.body.as_ref().map(|body| match body {
                    TransportBody::Wire(bytes) => format!("wire({} bytes)", bytes.len()),
                    TransportBody::Views(body) => {
                        format!("views({} bytes)", bytes::Buf::remaining(body))
                    }
                    TransportBody::Plan(_) => "plan".to_string(),
                    TransportBody::WebSocket(operation) => {
                        format!("websocket({} messages)", operation.messages().len())
                    }
                    TransportBody::Value(_) => "value".to_string(),
                }),
            )
            // Names only: header and query values can carry credentials.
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
            .field("recorded_api_time_ns", &self.recorded_api_time_ns)
            .field("recorded_ttft_ns", &self.recorded_ttft_ns)
            .finish()
    }
}

impl TransportRequest {
    /// Build a minimal request bound to one measurement identity.
    pub fn new(uuid: Uuid, input_length: usize, max_output_tokens: usize) -> Self {
        Self {
            uuid,
            input_length,
            max_output_tokens,
            prompt_text: None,
            body: None,
            headers: HeaderList::new(),
            parameters: crate::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: false,
            x_correlation_id: None,
            is_final_turn: true,
            response_capture: ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
        }
    }
}

impl crate::model::exchange::dispatch::Dispatchable for TransportRequest {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `Dispatchable` is `Send + Sync` and `TransportRequest` implements it, so
    /// everything reachable from a field must be too. A body form that acquired
    /// interior mutability (a materialization cache, say) breaks this as a
    /// compile error rather than as a lint.
    #[test]
    fn a_request_stays_send_and_sync() {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TransportRequest>();
        assert_send_sync::<TransportBody>();
    }

    /// `ResponseCapture` rides every request on the hot path as a small copyable token.
    #[test]
    fn response_capture_stays_copy() {
        const fn assert_copy<T: Copy>() {}
        assert_copy::<ResponseCapture>();
        assert_eq!(ResponseCapture::default(), ResponseCapture::Auto);
        assert_ne!(ResponseCapture::TextOnly, ResponseCapture::Auto);
        assert!(std::mem::size_of::<ResponseCapture>() <= 16);
    }

    #[test]
    fn debug_summarizes_the_body_and_hides_credentials() {
        let mut request = TransportRequest::new(Uuid::nil(), 4, 2);
        request.body = Some(TransportBody::Wire(Bytes::from_static(b"{\"a\":1}")));
        request
            .headers
            .insert("authorization".to_string(), "Bearer secret".to_string());
        request.parameters = crate::model::exchange::query::QueryParams::from([
            ("api_key", "query-secret"),
            ("rows", "nonsecret-query-value"),
        ]);
        request.endpoint_path = Some(
            "https://user:password@example.invalid/v1?token=endpoint-secret&rows=10".to_string(),
        );
        request.x_correlation_id = Some("fake-session-secret".to_string());

        let rendered = format!("{request:?}");
        assert!(rendered.contains("wire(7 bytes)"), "{rendered}");
        assert!(rendered.contains("authorization"), "{rendered}");
        assert!(rendered.contains("parameter_names"), "{rendered}");
        assert!(rendered.contains("api_key"), "{rendered}");
        assert!(rendered.contains("rows"), "{rendered}");
        assert!(
            rendered.contains("x_correlation_id: Some(\"<redacted>\")"),
            "{rendered}"
        );
        assert!(
            rendered.contains("endpoint_path: Some(\"<redacted>\")"),
            "{rendered}"
        );
        for secret in [
            "Bearer secret",
            "query-secret",
            "nonsecret-query-value",
            "user:password",
            "endpoint-secret",
            "fake-session-secret",
        ] {
            assert!(!rendered.contains(secret), "{rendered}");
        }
    }
}
