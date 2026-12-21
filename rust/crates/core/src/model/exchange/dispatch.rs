// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary-owned transport-neutral dispatch seam.
//!
//! A scheduler drives transport-native requests through [`RequestSink`];
//! measurements flow through [`RequestObserver`] into a host collector.
//!
//! Each request type implements [`Dispatchable`], keeping engine and wire types
//! behind the trait. Nothing here reaches an engine, router, KV, HTTP, or gRPC
//! type, so a transport plugin links this module without the runtime.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use uuid::Uuid;

/// Terminal disposition of one dispatched request.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayTerminalStatus {
    /// The request reached a complete successful terminal response.
    Completed,
    /// Admission control refused the request before dispatch.
    Rejected,
    /// The request was canceled before reaching a terminal response.
    Canceled,
    /// The request terminated with a transport or application error.
    Failed,
}

/// Semantic class of one streamed token-like content delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservedTokenKind {
    /// User-visible output content (including tool-call content).
    Output,
    /// Reasoning-only content emitted before user-visible output.
    Reasoning,
    /// One frame carrying BOTH reasoning and user-visible output content — the
    /// reasoning-to-content transition chunk. It is an output observation for
    /// first-output-token timing (the oracle qualifies the frame on non-empty
    /// content regardless of reasoning) and a reasoning observation for the
    /// reasoning channel.
    Mixed,
}

/// Authoritative server-reported token usage for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObservedUsage {
    /// Prompt-token count, when the endpoint returned it.
    pub prompt_tokens: Option<usize>,
    /// Completion-token count, when the endpoint returned it.
    pub completion_tokens: Option<usize>,
    /// Explicit provider total, when reported.
    pub total_tokens: Option<usize>,
    /// Provider-reported reasoning-token count.
    pub reasoning_tokens: Option<usize>,
    /// Cumulative completion tokens on the first content-bearing streamed chunk.
    pub first_content_chunk_tokens: Option<usize>,
    /// Transport-local latch: a first nonempty content usage was examined,
    /// even if it omitted completion tokens. Not retained by metric compaction.
    pub first_content_chunk_usage_seen: bool,
    /// Prompt tokens served from a cache.
    pub prompt_cache_read_tokens: Option<usize>,
    /// Prompt tokens written into a cache.
    pub prompt_cache_write_tokens: Option<usize>,
    /// Explicit prompt cache misses, when reported separately.
    pub prompt_cache_miss_tokens: Option<usize>,
    /// Prompt audio tokens reported in provider usage details.
    pub prompt_audio_tokens: Option<usize>,
    /// Completion audio tokens reported in provider usage details.
    pub completion_audio_tokens: Option<usize>,
    /// Accepted predicted-output tokens.
    pub accepted_prediction_tokens: Option<usize>,
    /// Rejected predicted-output tokens.
    pub rejected_prediction_tokens: Option<usize>,
    /// Tool-definition prompt tokens reported separately by the provider.
    pub tool_use_prompt_tokens: Option<usize>,
    /// Prompt audio duration in seconds, distinct from audio-token counts.
    pub prompt_audio_seconds: Option<f64>,
    /// Number of output token IDs an endpoint echoed back under
    /// `return_token_ids`. Only the LENGTH crosses this seam: the struct is
    /// `Copy` and per-observation, so the ID vector itself travels the artifact
    /// path instead. This is an independent cross-check of the text-derived
    /// output sequence length, never a replacement for it.
    pub output_token_ids_count: Option<usize>,
    /// Provider prompt usage eligible for failed-request input accounting after
    /// a successfully parsed, contentless HTTP 2xx response. Never synthesized
    /// from request counts; never set for non-2xx, transport, parse, cancellation
    /// or Responses lifecycle failures.
    pub server_error_input: Option<usize>,
}

/// Count-free request observations copied before terminal reconciliation.
///
/// Timestamps are relative to the run origin. Token counts retain the full
/// server-reported width and presence; frame count is not a token count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObservedRequestScalars {
    /// Original worker-observed credit arrival.
    pub credit_issued_ns: i64,
    /// Original worker-observed dispatch admission, when present.
    pub dispatch_start_ns: Option<i64>,
    /// First content-bearing frame.
    pub first_token_ns: Option<i64>,
    /// Last content-bearing frame.
    pub last_token_ns: Option<i64>,
    /// Number of content-bearing frames without integer narrowing.
    pub token_frame_count: usize,
    /// Full authoritative endpoint usage, not client token accounting.
    pub usage: ObservedUsage,
    /// The request's first content-bearing frame was an explicit empty chunk
    /// retained under the chat `allow_empty_content` opt-in.
    ///
    /// That frame anchored TTFT without delivering a token, so the ITL divisor
    /// uses the whole output sequence length instead of the first-chunk-aware
    /// `OSL - 1` fallback, matching the oracle's `_decode_token_count`.
    pub first_content_chunk_explicit_empty: bool,
}

/// Engine-neutral per-request speculative-decoding acceptance facts.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ObservedSpecDecodeAcceptance {
    /// Serving engine that produced the raw statistics.
    pub engine: String,
    /// Mean emitted tokens per verification step, including the bonus token.
    pub mean_acceptance_length: f64,
    /// Accepted draft tokens divided by proposed draft tokens as a fraction.
    pub draft_acceptance_rate: f64,
    /// Accepted draft count mapped to the number of matching verification steps.
    pub acceptance_histogram: BTreeMap<u64, u64>,
    /// Accepted draft tokens, excluding bonus tokens.
    pub num_accepted_draft_tokens: u64,
    /// Proposed draft tokens counted toward acceptance.
    pub num_draft_tokens: u64,
    /// Number of speculative verification steps.
    pub num_spec_steps: u64,
    /// Fixed maximum draft length per step, when reported.
    pub num_spec_tokens: Option<u64>,
    /// Completion-token count from the reconciled response usage.
    pub completion_tokens: Option<u64>,
    /// Ordered accepted-draft counts per verification step, when reported.
    pub per_step_accepted: Option<Vec<u64>>,
    /// Ordered proposed-draft counts per verification step, when reported.
    pub per_step_drafted: Option<Vec<u64>>,
}

// Artifact JSON omits absent optional facts like the reference `exclude_none`
// dump; the positional MessagePack custody used by distributed record and
// column partitions must emit every slot or the eleven-element decoder fails.
impl serde::Serialize for ObservedSpecDecodeAcceptance {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let human = serializer.is_human_readable();
        let omitted = usize::from(self.num_spec_tokens.is_none())
            + usize::from(self.completion_tokens.is_none())
            + usize::from(self.per_step_accepted.is_none())
            + usize::from(self.per_step_drafted.is_none());
        let mut state = serializer.serialize_struct(
            "ObservedSpecDecodeAcceptance",
            if human { 11 - omitted } else { 11 },
        )?;
        state.serialize_field("engine", &self.engine)?;
        state.serialize_field("mean_acceptance_length", &self.mean_acceptance_length)?;
        state.serialize_field("draft_acceptance_rate", &self.draft_acceptance_rate)?;
        state.serialize_field("acceptance_histogram", &self.acceptance_histogram)?;
        state.serialize_field("num_accepted_draft_tokens", &self.num_accepted_draft_tokens)?;
        state.serialize_field("num_draft_tokens", &self.num_draft_tokens)?;
        state.serialize_field("num_spec_steps", &self.num_spec_steps)?;
        if !human || self.num_spec_tokens.is_some() {
            state.serialize_field("num_spec_tokens", &self.num_spec_tokens)?;
        }
        if !human || self.completion_tokens.is_some() {
            state.serialize_field("completion_tokens", &self.completion_tokens)?;
        }
        if !human || self.per_step_accepted.is_some() {
            state.serialize_field("per_step_accepted", &self.per_step_accepted)?;
        }
        if !human || self.per_step_drafted.is_some() {
            state.serialize_field("per_step_drafted", &self.per_step_drafted)?;
        }
        state.end()
    }
}

/// Server-reported endpoint load, as carried by one ORCA (Open Request Cost
/// Aggregation) `endpoint-load-metrics` response header.
///
/// This is a transport-level fact: any endpoint behind an ORCA-aware router can
/// carry it, so it is observed without an endpoint-specific parse. Named fields
/// mirror `xds.data.orca.v3.OrcaLoadReport` and stay absent when the report
/// omits them; `raw` always retains the verbatim header value so an
/// unrecognized dialect is still reportable. The maps are ordered so derived
/// artifacts serialize deterministically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservedLoadReport {
    /// Verbatim header value, before any format-tagged decoding.
    pub raw: String,
    /// Reported CPU utilization.
    pub cpu_utilization: Option<f64>,
    /// Reported memory utilization.
    pub mem_utilization: Option<f64>,
    /// Reported application-defined utilization.
    pub application_utilization: Option<f64>,
    /// Reported fractional requests per second.
    pub rps_fractional: Option<f64>,
    /// Reported errors per second.
    pub eps: Option<f64>,
    /// Open set of named cost metrics reported by the endpoint.
    pub named_metrics: BTreeMap<String, f64>,
    /// Open set of named utilization values reported by the endpoint.
    pub utilization: BTreeMap<String, f64>,
}

/// Endpoint-specific modality facts that feed native metrics without exposing
/// endpoint wire models to the transport-neutral observer seam.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObservedEndpointMetrics {
    /// Number of image inputs in the exact request payload.
    pub num_images: Option<usize>,
    /// Server-reported video inference duration in seconds.
    pub video_inference_seconds: Option<f64>,
    /// Server-reported peak video-generation memory in MiB.
    pub video_peak_memory_mb: Option<f64>,
    /// Number of tool-call items emitted in this turn's terminal response.
    pub tool_call_count: Option<usize>,
    /// Tokens of tool-call payloads (function_call arguments + custom_tool_call input).
    pub tool_payload_tokens: Option<usize>,
}

/// Terminal application-event lag facts emitted by a WebSocket operation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObservedRoundTripMetrics {
    /// Last content event minus the final flushed measured-input event, in ns.
    pub last_send_to_last_content_ns: Option<i64>,
    /// Difference between content and input timestamp means, in ns.
    pub mean_timestamp_lag_ns: Option<f64>,
}

/// Stable inference route selected after connection establishment policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportRoute {
    /// Native WebSocket execution.
    Websocket,
    /// Prepared HTTP server-sent-event fallback.
    HttpSse,
}

impl TransportRoute {
    /// Stable artifact spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Websocket => "websocket",
            Self::HttpSse => "http_sse",
        }
    }
}

/// Stable reason an HTTP/SSE route replaced WebSocket before request send.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportFallbackReason {
    /// DNS, TCP, or pre-application handshake I/O failed.
    NetworkConnect,
    /// The peer explicitly does not expose the requested WebSocket upgrade.
    UnsupportedUpgrade,
}

impl TransportFallbackReason {
    /// Stable artifact spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NetworkConnect => "network_connect",
            Self::UnsupportedUpgrade => "unsupported_upgrade",
        }
    }
}

/// Actual inference route selected after connection establishment policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObservedTransportRoute {
    /// Selected route.
    pub actual_route: TransportRoute,
    /// Stable allowlisted fallback reason, absent when no fallback occurred.
    pub fallback_reason: Option<TransportFallbackReason>,
}

/// Measurement hook fed by any sink. Timestamps are integer nanoseconds
/// relative to run start.
///
/// Nanoseconds, not `f64` milliseconds: transports hold `i64` nanoseconds and
/// observers store `i64` nanoseconds, so a millisecond seam would round-trip
/// `i64 -> f64 -> i64` on every event, and observers that round differently
/// could land the same event a nanosecond apart in two accumulators fed by one
/// sink.
///
/// The observer is intentionally local-loop friendly: it has no
/// `Send`/`Sync` supertraits, so thread-per-core workers can accumulate through
/// `Rc<RefCell<_>>` without a per-token mutex. A consumer that genuinely crosses
/// threads can still provide a thread-safe implementation.
///
/// TTFT is derived by the collector as the first
/// [`on_token`](RequestObserver::on_token), classified-token, or output-token
/// frame callback for a request, so sinks do not emit a separate first-token
/// event.
pub trait RequestObserver {
    /// Record request arrival with its input length and requested output length.
    fn on_arrival(
        &self,
        uuid: Uuid,
        arrival_ns: i64,
        input_length: usize,
        requested_output_length: usize,
    );
    /// Record admission (scheduling start), with the count of prefix-cache-reused input tokens.
    fn on_admit(&self, uuid: Uuid, admit_ns: i64, reused_input_tokens: usize);
    /// Record one output token observed at `at_ns`.
    fn on_token(&self, uuid: Uuid, at_ns: i64);
    /// Record one classified token delta.
    ///
    /// The default forwards the timestamp through [`on_token`](Self::on_token)
    /// and ignores the classification.
    fn on_classified_token(&self, uuid: Uuid, at_ns: i64, _kind: ObservedTokenKind) {
        self.on_token(uuid, at_ns);
    }
    /// Record one wire frame that delivered `tokens` user-visible output tokens.
    ///
    /// One call is one frame, never one call per token: a chunk carrying k
    /// token ids arrived at a single instant, so expanding it into k identical
    /// timestamps would inflate the inter-chunk-latency series.
    ///
    /// The default invokes [`on_classified_token`](Self::on_classified_token)
    /// once with [`ObservedTokenKind::Output`]; observers that need the count
    /// override it.
    fn on_output_tokens(&self, uuid: Uuid, at_ns: i64, _tokens: u64) {
        self.on_classified_token(uuid, at_ns, ObservedTokenKind::Output);
    }
    /// Record one content-bearing frame that delivered NO new tokens — the
    /// deduplicated Responses `output_text.done` placeholder. The oracle keeps
    /// that frame in `content_responses`, so inter-chunk latency and TTST walk
    /// its arrival gap while it contributes zero output tokens; dropping it
    /// from the token trace shortens both series.
    ///
    /// The default is a no-op: observers without a content-frame timing trace
    /// have nothing to record.
    fn on_empty_content_frame(&self, _uuid: Uuid, _at_ns: i64) {}
    /// Record the terminal server-usage observation.
    ///
    /// Individual fields remain absent when the endpoint reports no usage. The
    /// default is a no-op; observers that reconcile counts override it.
    fn on_usage(&self, _uuid: Uuid, _usage: ObservedUsage) {}
    /// Require strict server-usage token accounting for this request only.
    ///
    /// Used when a transport sends a stored-context continuation: client
    /// tokenization cannot see the server's retained context. Emit before the
    /// terminal event; missing usage stays absent, never a client fallback.
    fn on_server_token_count(&self, _uuid: Uuid) {}
    /// Record the terminal canonical speculative-decoding acceptance facts.
    fn on_spec_decode_acceptance(&self, _uuid: Uuid, _acceptance: &ObservedSpecDecodeAcceptance) {}
    /// Record a validated speculative-decoding payload with no verification steps.
    fn on_spec_decode_zero_step(&self, _uuid: Uuid) {}
    /// Record the server-reported endpoint load for this request.
    ///
    /// The default is a no-op, so an observer that does not correlate against
    /// server-reported load pays nothing for the hook.
    fn on_load_report(&self, _uuid: Uuid, _report: &ObservedLoadReport) {}
    /// Record endpoint-specific image/video facts.
    ///
    /// The default is a no-op so token-only transports and observers do not pay
    /// for modality handling.
    fn on_endpoint_metrics(&self, _uuid: Uuid, _metrics: ObservedEndpointMetrics) {}
    /// Declare the selected request endpoint's token-accounting eligibility.
    /// This is not evidence that a response actually produced tokens. Native
    /// metrics use it to exclude unsent synthetic input and client fallbacks;
    /// authoritative usage remains independent. Non-metrics observers ignore it.
    fn on_token_eligibility(
        &self,
        _uuid: Uuid,
        _input_token_eligible: bool,
        _produces_tokens: bool,
    ) {
    }
    /// Record transport-computed application-event lag facts before terminal status.
    fn on_round_trip_metrics(&self, _uuid: Uuid, _metrics: ObservedRoundTripMetrics) {}
    /// Record the actual route after any pre-application fallback decision.
    fn on_transport_route(&self, _uuid: Uuid, _route: ObservedTransportRoute) {}
    /// Record tokenizer-derived visible output/reasoning token counts over the
    /// fully reconstructed response text.
    ///
    /// An independent sibling of the per-chunk counts
    /// [`on_classified_token`](Self::on_classified_token) accumulates: one chunk
    /// can carry several tokenizer tokens, so the chunk count undercounts
    /// visible OSL. Observers that reconcile this override their final counts
    /// with these values, while still taking token-arrival timing from the
    /// chunk-granular events. `None` means no text was accumulated for that
    /// channel.
    fn on_visible_output_tokens(
        &self,
        _uuid: Uuid,
        _output_tokens: Option<usize>,
        _reasoning_tokens: Option<usize>,
    ) {
    }
    /// Record the client-side input token count of the request as it was sent.
    ///
    /// Sinks derive it after the response from the exact sent body, never
    /// before the first request byte, and replace the authored length given to
    /// [`on_arrival`](Self::on_arrival). `None` means the count is unavailable
    /// and the record carries no client ISL. Must precede
    /// [`on_terminal`](Self::on_terminal).
    fn on_input_tokens(&self, _uuid: Uuid, _input_tokens: Option<usize>) {}
    /// Observe original producer-known operation facts before cleanup or count awaits.
    ///
    /// Both timestamps are relative to the run origin. The producer emits once
    /// at its actual terminal with the original span, independently of reporting
    /// failure; prewire paths without that span must not fabricate one. Report
    /// freezing, reconciliation and completion do not emit this observation.
    /// The default neither settles response capture nor emits native terminal or
    /// count events. Consumers latch required-evidence failures independently of
    /// the genuine operation outcome.
    fn on_operation_settled(
        &self,
        _uuid: Uuid,
        _terminal: ReplayTerminalStatus,
        _original_start_ns: i64,
        _original_end_ns: i64,
    ) {
    }
    /// Mark the response settled before asynchronous post-response accounting.
    /// Cancellation must retain dispatch through its real terminal once set.
    fn on_response_settled(&self, _uuid: Uuid) {}
    /// Whether this request has entered post-response accounting.
    fn is_response_settled(&self, _uuid: Uuid) -> bool {
        false
    }
    /// Record terminal status for the request.
    fn on_terminal(&self, uuid: Uuid, status: ReplayTerminalStatus);
    /// Record terminal status at the run-relative terminal instant.
    ///
    /// The default preserves observers that only classify the request outcome.
    /// Collectors that reduce run duration from terminal completion override it.
    fn on_terminal_at(&self, uuid: Uuid, status: ReplayTerminalStatus, _at_ns: i64) {
        self.on_terminal(uuid, status);
    }
    /// Register workload dimensions for a request, before or after its arrival.
    ///
    /// The default is a no-op: only observers that build per-request metric
    /// records consume dimensions.
    fn register_metadata(
        &self,
        _uuid: Uuid,
        _metadata: crate::model::metrics::observer_metadata::RequestMetricMetadata,
    ) {
    }
    /// Retain the producer's transport timestamps and authoritative usage.
    ///
    /// The default is a no-op: only observers that build per-request metric
    /// records consume response facts.
    fn record_response(
        &self,
        _uuid: Uuid,
        _response: crate::model::metrics::observer_metadata::NativeResponseMetadata,
    ) {
    }
    /// Whether per-record exporter and analyzer identities (conversation and
    /// correlation ids) registered through
    /// [`register_metadata`](Self::register_metadata) are retained.
    ///
    /// A producer may skip building identities an observer would discard. The
    /// default is `false`: an observer that keeps no records retains none.
    fn retains_record_dimensions(&self) -> bool {
        false
    }
}

/// Transport-independent request metadata exposed to sinks and observers.
pub trait Dispatchable: Send + Sync {
    /// Stable per-request identifier used to correlate observer events.
    fn uuid(&self) -> Uuid;
    /// Prompt length in tokens, for measurement accounting.
    fn input_length(&self) -> usize;
    /// Maximum number of output tokens to request.
    fn max_output_tokens(&self) -> usize;
}

/// Dispatch one request of type `R` to a terminal state, resolving on completion.
///
/// Implementations emit measurement events through `obs`. `dispatch` returns
/// `Err` only on a transport/dispatch failure the caller should surface; a
/// request that completes with an error terminal status returns `Ok(())` after
/// emitting `obs.on_terminal(..)`.
///
/// `?Send`: the sink is driven on a single-threaded `LocalSet` (the hyper
/// transport is `!Send`, holding `Rc<dyn Clock>`), so neither the sink nor its
/// dispatch future is required to be `Send`.
#[async_trait::async_trait(?Send)]
pub trait RequestSink<R: Dispatchable> {
    /// Dispatch `req`, awaiting terminal completion.
    async fn dispatch(&self, req: R, obs: &dyn RequestObserver) -> anyhow::Result<()>;
}

/// Post-dispatch record-processing seam shared by ordinary workloads.
///
/// Consumers such as accuracy grading and streaming turn closure attach here
/// without owning transport or issuance policy.
#[async_trait::async_trait(?Send)]
pub trait TurnRecordProcessor {
    /// Observe the original issued credit before dispatch placement, including
    /// credits that the phase later cancels without any terminal record.
    fn on_issue(&self, _credit: &crate::model::exchange::credit::IssuedCredit) {}

    /// Process one terminal turn after normal measurement facts are recorded.
    async fn process(
        &self,
        credit: &crate::model::exchange::credit::IssuedCredit,
        outcome: &crate::model::exchange::measure::TurnDispatchOutcome,
    ) -> anyhow::Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct TinyRequest {
        uuid: Uuid,
        input_length: usize,
        max_output_tokens: usize,
    }
    impl Dispatchable for TinyRequest {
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

    #[derive(Default)]
    struct RecordingObserver {
        tokens: Mutex<Vec<(Uuid, i64)>>,
    }
    impl RequestObserver for RecordingObserver {
        fn on_arrival(&self, _u: Uuid, _a: i64, _i: usize, _o: usize) {}
        fn on_admit(&self, _u: Uuid, _a: i64, _r: usize) {}
        fn on_token(&self, u: Uuid, at: i64) {
            self.tokens
                .lock()
                .expect("recording observer mutex is never poisoned in this test")
                .push((u, at));
        }
        fn on_terminal(&self, _u: Uuid, _s: ReplayTerminalStatus) {}
    }

    struct EchoSink;
    #[async_trait::async_trait(?Send)]
    impl RequestSink<TinyRequest> for EchoSink {
        async fn dispatch(
            &self,
            req: TinyRequest,
            obs: &dyn RequestObserver,
        ) -> anyhow::Result<()> {
            obs.on_arrival(req.uuid(), 0, req.input_length(), req.max_output_tokens());
            for i in 0..req.max_output_tokens() {
                obs.on_token(req.uuid(), i as i64);
            }
            obs.on_terminal(req.uuid(), ReplayTerminalStatus::Completed);
            Ok(())
        }
    }

    #[tokio::test]
    async fn sink_emits_one_token_per_output() {
        let obs = RecordingObserver::default();
        let req = TinyRequest {
            uuid: Uuid::nil(),
            input_length: 3,
            max_output_tokens: 5,
        };
        EchoSink.dispatch(req, &obs).await.expect("echo dispatch");
        assert_eq!(obs.tokens.lock().expect("observer mutex").len(), 5);
    }

    fn spec_decode_acceptance_fixture(
        num_spec_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        per_step_accepted: Option<Vec<u64>>,
        per_step_drafted: Option<Vec<u64>>,
    ) -> ObservedSpecDecodeAcceptance {
        ObservedSpecDecodeAcceptance {
            engine: "test-engine".into(),
            mean_acceptance_length: 2.5,
            draft_acceptance_rate: 0.5,
            acceptance_histogram: BTreeMap::from([(1, 2)]),
            num_accepted_draft_tokens: 2,
            num_draft_tokens: 4,
            num_spec_steps: 2,
            num_spec_tokens,
            completion_tokens,
            per_step_accepted,
            per_step_drafted,
        }
    }

    #[test]
    fn spec_decode_acceptance_json_omits_absent_optional_facts() {
        let optional = [
            "num_spec_tokens",
            "completion_tokens",
            "per_step_accepted",
            "per_step_drafted",
        ];
        let absent = spec_decode_acceptance_fixture(None, None, None, None);
        let value = serde_json::to_value(&absent).expect("serialize spec decode acceptance");
        let object = value.as_object().expect("acceptance is an object");
        for field in optional {
            assert!(!object.contains_key(field), "unexpected {field}: {value}");
        }
        assert_eq!(object.len(), 7, "{value}");

        let present =
            spec_decode_acceptance_fixture(Some(3), Some(10), Some(vec![1, 1]), Some(vec![3, 3]));
        let value = serde_json::to_value(&present).expect("serialize spec decode acceptance");
        let object = value.as_object().expect("acceptance is an object");
        for field in optional {
            assert!(object.contains_key(field), "missing {field}: {value}");
        }
        assert_eq!(object.len(), 11, "{value}");
        let restored: ObservedSpecDecodeAcceptance =
            serde_json::from_value(value).expect("deserialize spec decode acceptance");
        assert_eq!(restored, present);
    }

    #[test]
    fn spec_decode_acceptance_messagepack_keeps_every_positional_slot() {
        let cases = [
            // All absent, including leading and trailing facts.
            spec_decode_acceptance_fixture(None, None, None, None),
            // vLLM summary: absent trailing facts.
            spec_decode_acceptance_fixture(Some(3), Some(10), None, None),
            // SGLang with usage: absent leading fact, present interior fact.
            spec_decode_acceptance_fixture(None, Some(10), None, None),
            // Absent leading fact with present trailing facts.
            spec_decode_acceptance_fixture(None, None, Some(vec![1, 1]), Some(vec![3, 3])),
            // Present leading facts with absent trailing facts.
            spec_decode_acceptance_fixture(Some(3), None, Some(vec![1, 1]), None),
            // All present.
            spec_decode_acceptance_fixture(Some(3), Some(10), Some(vec![1, 1]), Some(vec![3, 3])),
        ];
        for acceptance in cases {
            let wire = rmp_serde::to_vec(&acceptance).expect("encode spec decode acceptance");
            let restored: ObservedSpecDecodeAcceptance =
                rmp_serde::from_slice(&wire).expect("decode spec decode acceptance");
            assert_eq!(restored, acceptance);
        }
    }

    #[test]
    fn load_report_round_trips_with_deterministic_map_order() {
        let mut named_metrics = BTreeMap::new();
        named_metrics.insert("queue_depth".to_string(), 12.0);
        named_metrics.insert("kv_cache".to_string(), 0.5);
        let report = ObservedLoadReport {
            raw: "<verbatim header>".to_string(),
            cpu_utilization: Some(0.25),
            mem_utilization: None,
            application_utilization: None,
            rps_fractional: Some(101.5),
            eps: None,
            named_metrics,
            utilization: BTreeMap::new(),
        };
        let json = serde_json::to_string(&report).expect("serialize load report");
        assert!(
            json.find("kv_cache").expect("kv_cache key")
                < json.find("queue_depth").expect("queue_depth key"),
            "BTreeMap must serialize map keys in sorted order: {json}"
        );
        let decoded: ObservedLoadReport =
            serde_json::from_str(&json).expect("deserialize load report");
        assert_eq!(decoded, report);
    }

    #[test]
    fn default_operation_settlement_has_no_measurement_side_effects() {
        struct RejectMeasurement;
        impl RequestObserver for RejectMeasurement {
            fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {
                panic!("operation facts must not register native arrival");
            }
            fn on_admit(&self, _: Uuid, _: i64, _: usize) {
                panic!("operation facts must not register native admission");
            }
            fn on_token(&self, _: Uuid, _: i64) {
                panic!("operation facts must not emit tokens");
            }
            fn on_usage(&self, _: Uuid, _: ObservedUsage) {
                panic!("operation facts must not emit usage");
            }
            fn on_input_tokens(&self, _: Uuid, _: Option<usize>) {
                panic!("operation facts must not emit input counts");
            }
            fn on_visible_output_tokens(&self, _: Uuid, _: Option<usize>, _: Option<usize>) {
                panic!("operation facts must not emit output counts");
            }
            fn on_response_settled(&self, _: Uuid) {
                panic!("operation facts must not fabricate a response witness");
            }
            fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {
                panic!("operation facts must not reconcile a native terminal");
            }
        }
        let observer: &dyn RequestObserver = &RejectMeasurement;
        let uuid = Uuid::from_u128(31);
        for terminal in [
            ReplayTerminalStatus::Completed,
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Canceled,
            ReplayTerminalStatus::Rejected,
        ] {
            observer.on_operation_settled(uuid, terminal, -11, 37);
            assert!(!observer.is_response_settled(uuid));
        }
    }

    #[test]
    fn default_load_report_hook_is_a_no_op() {
        let obs = RecordingObserver::default();
        obs.on_load_report(
            Uuid::from_u128(3),
            &ObservedLoadReport {
                raw: "TEXT cpu_utilization=0.9".to_string(),
                cpu_utilization: Some(0.9),
                mem_utilization: None,
                application_utilization: None,
                rps_fractional: None,
                eps: None,
                named_metrics: BTreeMap::new(),
                utilization: BTreeMap::new(),
            },
        );
        assert!(obs.tokens.lock().expect("observer mutex").is_empty());
    }

    #[test]
    fn output_token_frame_defaults_to_one_classified_token_callback() {
        let obs = RecordingObserver::default();
        let uuid = Uuid::from_u128(7);
        obs.on_output_tokens(uuid, 1_000_000, 3);
        assert_eq!(
            *obs.tokens.lock().expect("observer mutex"),
            vec![(uuid, 1_000_000)]
        );
    }
}
