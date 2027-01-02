// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-neutral record-ingest DTOs for the metrics plane.
//!
//! Ingest records deliberately carry raw measurement facts and optional explicit
//! metric overrides. Accumulators decide which catalog rows are computable for a
//! given export context; producers only fill this shape.
//!
//! The frame log ([`Frame`], [`Trace`]) is worker-local and ingest-time only:
//! compute runs over it once at fold, then the trace is dropped with the
//! request that owned it. Frame is not Serialize, and the column store carries no frame
//! column.

use std::borrow::Cow;

use crate::fsio::quantity::Ts;
use crate::model::exchange::dispatch::ObservedLoadReport;
use crate::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use crate::model::exchange::dispatch::TransportFallbackReason;
use crate::model::exchange::dispatch::TransportRoute;
use crate::model::exchange::endpoint_models::FrameKind;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::RichTraceData;
use crate::model::metrics::value::MetricValue;
use crate::model::metrics::window::Phase;
use crate::model::report::metric_tag::MetricTagId;
use serde::{Deserialize, Serialize};

/// Stable model and selected-endpoint dimensions for one inference request.
///
/// Retaining the selected pair lets multi-model or multi-endpoint runs emit
/// labeled series instead of folding every request into one unlabeled aggregate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ModelEndpoint {
    /// Fully resolved endpoint URL selected for the request.
    pub endpoint_url: Option<String>,
    /// Model carried by the dispatched request.
    pub model: Option<String>,
}

/// Actual transport route retained for one completed request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportRouteMetadata {
    /// Stable selected route, absent when the transport does not report it.
    pub actual_route: Option<TransportRoute>,
    /// Stable fallback reason, absent when no alternative route was selected.
    pub fallback_reason: Option<TransportFallbackReason>,
}

/// Token counts attached to a completed request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCounts {
    /// Input tokens sent to the model.
    pub input: Option<u64>,
    /// Client-tokenized input count for client-count error accounting.
    ///
    /// Absent in server-count mode, matching the pinned Python parser's
    /// disabled input tokenization on transport errors. `input` separately
    /// carries server prompt usage when that mode has an actual observation.
    #[serde(default)]
    pub client_input: Option<u64>,
    /// Output tokens produced by the model, excluding reasoning tokens.
    pub output: Option<u64>,
    /// Reasoning tokens reported by the model.
    pub reasoning: Option<u64>,
    /// Requested output sequence length, when known from request parameters.
    pub requested_output: Option<u64>,
    /// Cumulative completion tokens delivered through the first content chunk.
    #[serde(default)]
    pub first_content_chunk_tokens: Option<u64>,
    /// Number of output token IDs an endpoint echoed back under
    /// `return_token_ids`. An independent cross-check of `output`, never a
    /// substitute for it: `output_sequence_length()` stays text-derived only.
    #[serde(default)]
    pub output_token_ids_count: Option<u64>,
    /// Producer-authorized server prompt usage for content-validation errors.
    ///
    /// Absent in client-count mode and on HTTP/transport/parser/cancel or
    /// provider lifecycle failures. Appended for the positional same-binary
    /// retained-record wire; never conditionally skipped during serialization.
    #[serde(default)]
    pub server_error_input: Option<u64>,
    /// Whether this record uses strict server-count authority, either from the
    /// collector default, resolved endpoint profile, or transport promotion.
    /// Request-local even in mixed-profile runs; disables discrepancy metrics.
    /// Appended and always serialized for the same-binary retained-record wire.
    #[serde(default)]
    pub uses_server_counts: bool,
    /// The request's first content-bearing frame was an explicit empty chunk
    /// retained under the chat `allow_empty_content` opt-in.
    ///
    /// The oracle's ITL divisor (`_decode_token_count`) returns the whole
    /// output sequence length in that case instead of `OSL - 1`, because the
    /// frame that set TTFT delivered no token. Appended for the positional
    /// retained-record wire; see `RecordIngest`'s struct-level note.
    #[serde(default)]
    pub first_content_chunk_explicit_empty: bool,
}

impl TokenCounts {
    /// Returns OSL including reasoning, preserving absent-vs-zero semantics.
    pub fn output_sequence_length(self) -> Option<u64> {
        (self.output.is_some() || self.reasoning.is_some())
            .then_some(self.output.unwrap_or(0) + self.reasoning.unwrap_or(0))
    }
}

/// Usage fields reported by an endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageMetrics {
    /// Prompt tokens from endpoint usage.
    pub prompt_tokens: Option<u64>,
    /// Completion tokens from endpoint usage.
    pub completion_tokens: Option<u64>,
    /// Total tokens from endpoint usage.
    pub total_tokens: Option<u64>,
    /// Reasoning tokens from endpoint usage.
    pub reasoning_tokens: Option<u64>,
    /// Prompt audio tokens from endpoint usage.
    pub prompt_audio_tokens: Option<u64>,
    /// Completion audio tokens from endpoint usage.
    pub completion_audio_tokens: Option<u64>,
    /// Accepted prediction tokens from endpoint usage.
    pub accepted_prediction_tokens: Option<u64>,
    /// Rejected prediction tokens from endpoint usage.
    pub rejected_prediction_tokens: Option<u64>,
    /// Prompt cache-read tokens from endpoint usage.
    pub prompt_cache_read_tokens: Option<u64>,
    /// Prompt cache-write tokens from endpoint usage.
    pub prompt_cache_write_tokens: Option<u64>,
    /// Prompt cache-miss tokens from endpoint usage.
    pub prompt_cache_miss_tokens: Option<u64>,
    /// Tool-use prompt tokens from endpoint usage.
    pub tool_use_prompt_tokens: Option<u64>,
    /// Prompt audio duration from endpoint usage.
    pub prompt_audio_seconds: Option<f64>,
}

impl UsageMetrics {
    /// Whether the endpoint reported a usage block at all.
    ///
    /// Presence, not non-zero-ness: an endpoint that reports every count as
    /// zero still reported usage, and the capability that gates the `usage_*`
    /// metrics must say so.
    pub fn is_present(&self) -> bool {
        self.prompt_tokens.is_some()
            || self.completion_tokens.is_some()
            || self.total_tokens.is_some()
            || self.reasoning_tokens.is_some()
            || self.prompt_audio_tokens.is_some()
            || self.completion_audio_tokens.is_some()
            || self.accepted_prediction_tokens.is_some()
            || self.rejected_prediction_tokens.is_some()
            || self.prompt_cache_read_tokens.is_some()
            || self.prompt_cache_write_tokens.is_some()
            || self.prompt_cache_miss_tokens.is_some()
            || self.tool_use_prompt_tokens.is_some()
            || self.prompt_audio_seconds.is_some()
    }
}

/// HTTP timing trace attached to a request.
pub(crate) use crate::model::exchange::measure::RequestTrace;

/// Token delta carried by one frame.
///
/// Exactly one `Frame` corresponds to exactly one wire frame; this holds the
/// per-frame token count so expanding one chunk into k identical timestamps is
/// inexpressible.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenDelta {
    /// Output tokens generated in this frame.
    pub output: u64,
    /// Reasoning tokens generated in this frame.
    pub reasoning: u64,
}

/// One classified wire frame within a request trace.
///
/// `Frame` is intentionally NOT `Serialize` — it has no storage, wire, or merge
/// form. The log is consumed once at fold, in the worker that produced it, and
/// is dropped there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Monotonic arrival timestamp.
    pub at: Ts,
    /// Frame role (token emission, metadata, or null).
    pub kind: FrameKind,
    /// Per-frame token counts.
    pub tokens: TokenDelta,
}

/// Worker-local request trace, consumed exactly once at fold.
///
/// The frames log is walked to compute TTFT, TTST, ICL, and token counts, then
/// dropped with the pending request that owned it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Trace {
    /// Classified wire frames in arrival order.
    pub frames: Vec<Frame>,
}

/// Pre-allocation ceiling for one request's frame log.
///
/// The requested output length is an authored request field, not a bound on
/// what the engine emits, so it must never be reserved verbatim. See
/// [`Trace::with_frame_capacity`].
const MAX_PREALLOCATED_FRAMES: usize = 4096;

/// The single-pass summary of a request's frame log.
///
/// Every field carries the value its [`Trace`] accessor returns. The fold reads
/// all of them for one record, and each accessor is an independent O(frames)
/// scan, so [`Trace::summarize`] gathers them in one walk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceSummary {
    /// Timestamp of the first content-bearing frame (TTFT).
    pub first_token_ns: Option<i64>,
    /// Timestamp of the second content-bearing frame (TTST).
    pub second_token_ns: Option<i64>,
    /// Timestamp of the first frame carrying output tokens (TTFO).
    pub first_output_token_ns: Option<i64>,
    /// Timestamp of the last content-bearing frame.
    pub last_token_ns: Option<i64>,
    /// Number of content-bearing frames.
    pub token_frame_count: u32,
    /// Inter-chunk gaps (ns) between adjacent token-emission frames.
    pub gaps_ns: Vec<i64>,
    /// Total output tokens across all frames.
    pub output_tokens: u64,
    /// Total reasoning tokens across all frames.
    pub reasoning_tokens: u64,
}

impl Trace {
    /// A trace sized for a request expected to emit `frames` content frames.
    ///
    /// Streaming requests push one frame per chunk, so a growing-from-zero Vec
    /// reallocates several times per request on the token hot path.
    ///
    /// `frames` is a *hint*, and callers pass an authored request length
    /// (`RequestObserver::on_arrival`'s `requested_output_length`, which a graph
    /// node's `max_tokens`, a dataset `osl`, or an engine profile can set to any
    /// value the author typed). Reserving it verbatim turns that value into an
    /// allocator request, so a large-but-well-formed number panics with
    /// `capacity overflow` in `RawVec::with_capacity` before any token arrives.
    /// The vector still grows normally past this cap, so a genuinely long
    /// stream is recorded in full.
    pub fn with_frame_capacity(frames: usize) -> Self {
        Self {
            frames: Vec::with_capacity(frames.min(MAX_PREALLOCATED_FRAMES)),
        }
    }

    /// Add a classified frame to the log.
    pub fn push_frame(&mut self, at: Ts, kind: FrameKind, output: u64, reasoning: u64) {
        self.frames.push(Frame {
            at,
            kind,
            tokens: TokenDelta { output, reasoning },
        });
    }

    /// Total output tokens across all frames.
    pub fn output_tokens(&self) -> u64 {
        self.frames.iter().map(|f| f.tokens.output).sum()
    }

    /// Total reasoning tokens across all frames.
    pub fn reasoning_tokens(&self) -> u64 {
        self.frames.iter().map(|f| f.tokens.reasoning).sum()
    }

    /// Timestamp of the first content-bearing frame (TTFT).
    pub fn first_token_ns(&self) -> Option<i64> {
        self.frames
            .iter()
            .find(|f| f.kind == FrameKind::TokenEmission)
            .map(|f| f.at.0)
    }

    /// Timestamp of the second content-bearing frame (TTST).
    pub fn second_token_ns(&self) -> Option<i64> {
        self.frames
            .iter()
            .filter(|f| f.kind == FrameKind::TokenEmission)
            .nth(1)
            .map(|f| f.at.0)
    }

    /// Inter-chunk latency: timestamp of each content-bearing frame.
    pub fn token_arrival_ns(&self) -> Vec<i64> {
        self.frames
            .iter()
            .filter(|f| f.kind == FrameKind::TokenEmission)
            .map(|f| f.at.0)
            .collect()
    }

    /// Timestamp of the last content-bearing frame.
    pub fn last_token_ns(&self) -> Option<i64> {
        self.frames
            .iter()
            .rev()
            .find(|f| f.kind == FrameKind::TokenEmission)
            .map(|f| f.at.0)
    }

    /// Number of content-bearing frames.
    ///
    /// One per wire frame, never per token: a token-ID chunk carrying k ids
    /// counts once.
    pub fn token_frame_count(&self) -> u32 {
        self.frames
            .iter()
            .filter(|f| f.kind == FrameKind::TokenEmission)
            .count() as u32
    }

    /// Timestamp of the first frame that carries output tokens (TTFO).
    pub fn first_output_token_ns(&self) -> Option<i64> {
        self.frames
            .iter()
            .find(|f| f.kind == FrameKind::TokenEmission && f.tokens.output > 0)
            .map(|f| f.at.0)
    }

    /// Inter-chunk gaps (ns) between adjacent token-emission frames.
    ///
    /// One walk over the frames, no intermediate arrival vector. See
    /// [`gaps_from_arrivals`] for the shared discard-on-inversion rule.
    pub fn gaps(&self) -> Vec<i64> {
        gaps_from_arrivals(
            self.frames
                .iter()
                .filter(|f| f.kind == FrameKind::TokenEmission)
                .map(|f| f.at.0),
        )
    }

    /// Summarizes the frame log in one walk.
    ///
    /// Equivalent to calling [`Self::first_token_ns`], [`Self::second_token_ns`],
    /// [`Self::first_output_token_ns`], [`Self::last_token_ns`],
    /// [`Self::token_frame_count`], [`Self::gaps`], [`Self::output_tokens`] and
    /// [`Self::reasoning_tokens`], but each of those is an independent O(frames)
    /// scan and the fold reads them all for the same record.
    pub fn summarize(&self) -> TraceSummary {
        let mut summary = TraceSummary::default();
        let mut previous_at: Option<i64> = None;
        let mut gaps_inverted = false;
        for frame in &self.frames {
            // Token totals span every frame, not just token-emission ones.
            summary.output_tokens += frame.tokens.output;
            summary.reasoning_tokens += frame.tokens.reasoning;
            if frame.kind != FrameKind::TokenEmission {
                continue;
            }
            summary.token_frame_count += 1;
            if summary.first_token_ns.is_none() {
                summary.first_token_ns = Some(frame.at.0);
            } else if summary.second_token_ns.is_none() {
                summary.second_token_ns = Some(frame.at.0);
            }
            if summary.first_output_token_ns.is_none() && frame.tokens.output > 0 {
                summary.first_output_token_ns = Some(frame.at.0);
            }
            summary.last_token_ns = Some(frame.at.0);
            if let Some(previous) = previous_at {
                if frame.at.0 < previous {
                    // A non-monotonic sequence discards the whole series, the
                    // same rule `gaps_from_arrivals` applies.
                    gaps_inverted = true;
                    summary.gaps_ns.clear();
                } else if !gaps_inverted {
                    summary.gaps_ns.push(frame.at.0 - previous);
                }
            }
            previous_at = Some(frame.at.0);
        }
        summary
    }
}

/// Adjacent deltas over a sequence of arrival timestamps.
///
/// The single definition of the ICL gap rule: `n` arrivals yield `n - 1`
/// gaps, and a non-monotonic sequence discards the whole series rather than
/// emitting a negative gap or a partial prefix -- matching Python's
/// `InterChunkLatencyMetric`, which raises on the first inversion and drops
/// the entire per-record metric rather than keeping gaps computed before it.
/// Every producer of `RecordIngest::gaps_ns` goes through here, so no
/// consumer re-checks ordering.
pub fn gaps_from_arrivals(arrivals: impl IntoIterator<Item = i64>) -> Vec<i64> {
    let arrivals = arrivals.into_iter();
    let mut gaps = Vec::with_capacity(arrivals.size_hint().0.saturating_sub(1));
    let mut previous: Option<i64> = None;
    for at in arrivals {
        if let Some(previous) = previous {
            if at < previous {
                return Vec::new();
            }
            gaps.push(at - previous);
        }
        previous = Some(at);
    }
    gaps
}

/// The worker identity a record carries when no execution path stamped one.
///
/// Every native execution path that owns a worker identity stamps it (a
/// `Independent` shard, a `Centralized` placement worker, a virtual
/// dry-run placement, a graph worker). This names the remaining case — a
/// single-loop run with no distinct worker to name — and keeps the single-worker
/// spelling a one-worker run emits. Kept next to [`RecordIngest`]
/// so every consumer of the identity — the per-record row builders in
/// `aiperf_results::records`, the shard and placement labels there, and the live OTLP
/// series in `aiperf_results::export::otel` — shares the one fallback.
pub const UNATTRIBUTED_WORKER_ID: &str = "rust-0";

/// The record's executing-worker identity for the per-record artifacts and live
/// metric series, falling back to [`UNATTRIBUTED_WORKER_ID`]. Shared by every
/// consumer so the JSONL, raw JSONL, CSV, and Parquet artifacts and the OTLP
/// `record_processor_id` series attribute agree per record.
pub fn record_worker_id(ingest: &RecordIngest) -> String {
    ingest
        .worker_id
        .clone()
        .unwrap_or_else(|| UNATTRIBUTED_WORKER_ID.to_string())
}

/// The exported identity of the workflow phase a record belongs to: the four
/// phase columns of a [`RecordIngest`] other than its binary [`Phase`].
///
/// The live capture paths stamp these columns after the observer builds the
/// record. A hosted run serializes the observer's record directly, so its
/// request metadata carries this identity from arrival instead
/// ([`crate::model::metrics::observer_metadata::RequestMetricMetadata::phase_identity`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecordPhaseIdentity {
    /// Authored workflow position; absent on a lowering-synthesized phase.
    pub phase_index: Option<usize>,
    /// Authored phase name; present exactly when `phase_index` is.
    pub phase_name: Option<String>,
    /// Semantic role, `warmup` or `profiling`.
    pub phase_kind: Option<Cow<'static, str>>,
    /// Dense position among profiling-kind phases; absent on warmup.
    pub profiling_index: Option<usize>,
}

impl RecordPhaseIdentity {
    /// Write these columns onto `ingest`, leaving its binary phase alone: a
    /// request can be warmup traffic inside a profiling phase.
    pub fn stamp(self, ingest: &mut RecordIngest) {
        ingest.phase_index = self.phase_index;
        ingest.phase_name = self.phase_name;
        ingest.phase_kind = self.phase_kind;
        ingest.profiling_index = self.profiling_index;
    }
}

/// One completed request record ready for metric ingestion.
///
/// Worker groups serialize captured records to the controller for global
/// dispatch-ordinal ingestion (`distributed::shard::RecordsShardPartition::to_bytes`,
/// via `rmp_serde::to_vec`).
// That encoding is POSITIONAL — struct fields go on the wire as a bare array,
// so the `#[serde(default)]` annotations below buy nothing there: inserting a
// field mid-struct shifts every later field whether or not it has a default.
// They are retained for the self-describing decoders (the JSON artifacts and
// test fixtures), where an older document genuinely omits a newer field.
// Distributed compatibility rests on every worker group running the same binary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordIngest {
    /// Absolute zero-based request slot assigned by the workload.
    ///
    /// This is the accumulator ROW the record is placed at, which is dense per
    /// store: a fold-and-drop shard numbers its own records `0..N_shard` so the
    /// shard stores concatenate. Use [`Self::global_dispatch_index`] for the
    /// run-wide ordinal.
    pub request_index: Option<usize>,
    /// Dense global dispatch ordinal over the whole run: the record's position in
    /// the single issuance order every worker group and worker thread tiles together.
    ///
    /// Distinct from `request_index`, which a fold-and-drop shard keeps store-local.
    /// `None` for a path that assigns no global ordinal — absent rather than
    /// fabricated, since a duplicated ordinal is worse than a missing one.
    #[serde(default)]
    pub global_dispatch_index: Option<usize>,
    /// Request correlation id.
    pub correlation_id: String,
    /// Session sequence number within the run.
    pub session_num: u64,
    /// Zero-based turn index within the session.
    pub turn_index: u32,
    /// Optional worker identity for per-worker analysis.
    pub worker_id: Option<String>,
    /// Global logical-worker placement sequence, when modeled.
    #[serde(default)]
    pub worker_assignment_index: Option<u64>,
    /// Optional conversation identity for multi-turn analysis.
    pub conversation_id: Option<String>,
    /// Model and selected endpoint used by this request.
    pub dimensions: ModelEndpoint,
    /// Actual transport route selected after fallback policy.
    #[serde(default)]
    pub transport: TransportRouteMetadata,
    /// Record phase.
    pub phase: Phase,
    /// Zero-based position in the authored workflow phase sequence.
    #[serde(default)]
    pub phase_index: Option<usize>,
    /// User-authored workflow phase name, when the run uses named multi-phase configs.
    #[serde(default)]
    pub phase_name: Option<String>,
    /// Semantic phase role (`warmup` or `profiling`) for named workflows.
    ///
    /// `Cow` because the role is drawn from a two-element closed set: every
    /// producer stores the borrowed literal, so a per-record `String`
    /// allocation is paid only by a decoder that owns its input.
    #[serde(default)]
    pub phase_kind: Option<Cow<'static, str>>,
    /// Zero-based index among profiling-kind phases in the authored workflow.
    #[serde(default)]
    pub profiling_index: Option<usize>,
    /// Request start timestamp in nanoseconds.
    pub start_ns: i64,
    /// Request end timestamp in nanoseconds.
    pub end_ns: i64,
    /// Timestamp of the last response that carried meaningful content, in
    /// nanoseconds. Distinct from `end_ns`, which is the transport terminal and
    /// can include a trailing usage-only chunk or `[DONE]` frame with no
    /// intervening await. `None` when no response ever carried content (e.g.
    /// an errored or empty request); [`Self::latency_ns`] falls back to
    /// `end_ns` in that case.
    #[serde(default)]
    pub last_content_ns: Option<i64>,
    /// Admit timestamp in nanoseconds.
    pub admit_ns: Option<i64>,
    /// Worker-local scheduling/dispatch timestamp in nanoseconds, from
    /// `RequestObserver::on_admit`.
    ///
    /// Distinct from `admit_ns` (the credit-issuance stamp): this is the
    /// later, worker-local moment the credit is actually dropped into worker
    /// scheduling, matching Python's `drop_perf_ns`.
    /// `admit_ns` names the rate limiter's issue instant — the in-process
    /// issuer's tick for local dispatch, and the controller's routing tick
    /// mapped into the executing worker group's timeline under controller-owned
    /// routing. Feeds
    /// `MetricTagId::CreditDropLatency`, which (like Python's
    /// `credit_drop_latency`) is only meaningful on the first turn of a
    /// conversation.
    #[serde(default)]
    pub credit_drop_ns: Option<i64>,
    /// First token timestamp in nanoseconds.
    pub first_token_ns: Option<i64>,
    /// Second token timestamp in nanoseconds.
    pub second_token_ns: Option<i64>,
    /// First non-reasoning output token timestamp in nanoseconds.
    pub first_output_token_ns: Option<i64>,
    /// Last content-bearing frame timestamp in nanoseconds.
    ///
    /// Paired with [`Self::first_token_ns`] and [`Self::token_frame_count`],
    /// these three scalars answer first/last/count without any per-record
    /// timestamp vector existing at all.
    #[serde(default)]
    pub last_token_ns: Option<i64>,
    /// Number of content-bearing frames observed for this request.
    ///
    /// One per wire frame, never per token: a token-ID chunk carrying k ids
    /// counts once. This is an SSE/chunk event count.
    #[serde(default)]
    pub token_frame_count: u32,
    /// Inter-chunk gaps in nanoseconds, between adjacent content-bearing frames.
    ///
    /// The ICL series itself rather than the timestamps it was derived from:
    /// `n` content frames yield `n - 1` gaps. Populated from [`Trace::gaps`] at
    /// fold, which enforces monotonicity by truncating at the first inversion,
    /// so every consumer reads an already-validated series and no downstream
    /// site re-checks ordering.
    #[serde(default)]
    pub gaps_ns: Vec<i64>,
    /// Whether the request ended in an error.
    pub errored: bool,
    /// Whether the request was canceled by policy.
    pub canceled: bool,
    /// Typed error detail for errored requests.
    ///
    /// Present only when the transport layer retains a structured [`ErrorDetails`] for this
    /// record. Absent (`None`) for successful requests and for error paths that do not yet
    /// thread through the detail.
    #[serde(default)]
    pub error_details: Option<ErrorDetails>,
    /// Token counts measured locally.
    pub tokens: TokenCounts,
    /// Optional endpoint usage.
    pub usage: UsageMetrics,
    /// Optional HTTP trace.
    pub http: RequestTrace,
    /// Audio input duration in seconds.
    pub audio_duration_s: Option<f64>,
    /// Number of images in the request.
    pub num_images: Option<u64>,
    /// Video inference time in seconds as reported by the endpoint.
    pub video_inference_seconds: Option<f64>,
    /// Video peak memory in megabytes.
    pub video_peak_memory_mb: Option<f64>,
    /// Number of tool-call items in this request's terminal response.
    #[serde(default)]
    pub tool_call_count: Option<u64>,
    /// Tokens of tool-call payloads delivered during this request.
    #[serde(default)]
    pub tool_payload_tokens: Option<u64>,
    /// Explicit metric values injected by endpoint, telemetry, or tests.
    pub metric_overrides: Vec<(MetricTagId, MetricValue)>,
    /// Canonical per-request speculative-decoding acceptance facts.
    #[serde(default)]
    pub spec_decode_acceptance: Option<ObservedSpecDecodeAcceptance>,
    /// The validated spec-decode payload ran no verification steps.
    #[serde(default)]
    pub spec_decode_zero_step: bool,
    /// Server-reported endpoint load for this request, when the endpoint
    /// returned an `endpoint-load-metrics` header.
    #[serde(default)]
    pub load_report: Option<ObservedLoadReport>,
    /// This request was a non-generating prewarm (authored `generate: false`).
    /// Excluded from every aggregate.
    #[serde(default)]
    pub is_prewarm: bool,
    /// True iff this request's error response was classified as a server-side
    /// context-overflow event by `aiperf_workloads::agentx::scenario::is_context_overflow_response`
    /// (Python `RequestRecord.context_overflow`).
    /// Stamped from the transport's captured error text at record time; absent
    /// (`false`) for successful requests and for error paths whose response text
    /// was never captured. Consumed by `MetricTagId::ContextOverflowCount`.
    #[serde(default)]
    pub context_overflow: bool,
    /// Loader-specific origin label (Weka reconstruction kind, SPEED-Bench
    /// category). Exported as `metadata.source_kind`.
    #[serde(default)]
    pub source_kind: Option<String>,
    /// True iff this record is a context-overflow event in a run whose scenario
    /// locks AGENTIC_REPLAY timing: the owner of the skip-path contract (Python
    /// `MetricRecordMetadata.context_overflow_skip`). The
    /// record still completes its credit and still reaches the worker-side raw
    /// and `outputs.json` artifacts (raw metadata carries this flag), but it is
    /// kept out of every accumulator, the error summary, and the records-side
    /// `records.jsonl`/CSV/Parquet artifacts. The metrics store counts it per
    /// phase on a side channel exported as `skipped_context_overflow_count`.
    /// Capture classifies terminal context-overflow events before metric ingestion.
    #[serde(default)]
    pub context_overflow_skip: bool,
    /// Oracle `agent_depth` (Python `CreditMetadata.agent_depth`): 0 for a root
    /// session, parent depth + 1 for branch children. 0 for every non-DAG
    /// record.
    #[serde(default)]
    pub agent_depth: u32,
    /// Oracle `parent_correlation_id`: the parent session's correlation id for
    /// post-turn FORK/SPAWN branch records; `None` (omitted on export) for root
    /// and pre-session SPAWN records and for every non-DAG record.
    #[serde(default)]
    pub parent_correlation_id: Option<String>,
    /// Oracle `root_correlation_id`: the lineage root's correlation id — the
    /// root session for the main tree, a pre-session SPAWN child's own id for
    /// its subtree (Python `effective_root_correlation_id`). `None` when no
    /// lineage was registered; record rows then fall back to the record's own
    /// non-empty `x_correlation_id`.
    #[serde(default)]
    pub root_correlation_id: Option<String>,
    /// `true` only on coordinator-synthesized pre-transport error records —
    /// the `RunCapture` fallbacks for a dispatch that failed or was canceled
    /// before the worker staged a record. The pinned oracle's matching paths
    /// (credit-processing error, conversation-retrieval error) build their
    /// `RecordContext` without
    /// `root_correlation_id` — the send-path stamp never runs — and
    /// the `exclude_none` writers then omit the field, so record rows gate
    /// the `effective_root_correlation_id` fallback on this flag to omit it
    /// identically.
    #[serde(default)]
    pub synthesized_pre_transport: bool,
    /// Retained rich HTTP trace for the `records.jsonl` `trace_data`
    /// projection, attached by the HTTP dispatch seam only when the
    /// run requests `--export-http-trace`; `None` otherwise and for every
    /// non-HTTP transport. Timestamps are run-origin-relative nanoseconds
    /// (rebased by the observer's `record_response`); the records writer
    /// projects them to wall-clock through its `OutputsWallClock`. Aggregated
    /// metrics never read this field; in distributed retain mode it rides the
    /// shard partition to the controller, which ignores it.
    ///
    /// Append-only: new `RecordIngest` fields only ever go at the end — a
    /// mid-struct insert shifts every later field under the positional
    /// rmp_serde wire encoding (see the struct-level doc).
    #[serde(default)]
    pub trace_data: Option<Box<RichTraceData>>,
    /// Whether the cancellation (`canceled`) aborted the dispatch before it began
    /// response accounting. LAST FIELD, append-only: see `trace_data`.
    ///
    /// An unabsorbed abort — an agent wall limit, an operator interruption —
    /// keeps `canceled` set, so the run's cancellation accounting, retry and
    /// resume behaviour are unchanged. Suite-owned published rows project it as
    /// a failure instead: `was_cancelled: false`, no cancellation time, and the
    /// generic native-transport error. The confirmed cancellation remains the
    /// pending exchange's mark, which the raw writer projects as a content-free
    /// `RequestCancellationError`/499. Profile-owned rows are unchanged.
    #[serde(default)]
    pub unabsorbed_abort: bool,
    /// Original trace coordinates. Appended for the positional retained-record wire.
    #[serde(default)]
    pub replay_source: Option<crate::model::exchange::replay_source::ReplaySource>,
    /// Pre-rendered cache-bust marker text for the record's session history
    /// (oracle `Credit.cache_bust_marker`, whitespace edges included); `None`
    /// when cache-bust is disabled. Feeds only the raw export row. Appended
    /// for the positional retained-record wire.
    #[serde(default)]
    pub cache_bust_marker: Option<String>,
    /// Oracle `CacheBustTarget` snake value; present exactly when
    /// `cache_bust_marker` is.
    #[serde(default)]
    pub cache_bust_target: Option<String>,
    /// Transport-observed cancellation instant (run-origin-relative), carried
    /// independently of the terminal `canceled` classification: a cancellation
    /// racing a completed response remains a recorded fact (oracle
    /// `RequestRecord.was_cancelled` keys on `cancellation_perf_ns`, not the
    /// outcome). Absent stays absent — never substituted with the transport
    /// terminal. Appended for the positional retained-record wire.
    #[serde(default)]
    pub cancellation_observed_ns: Option<i64>,
    /// Planned agent-workload facts (`generated_agent` graph source); `None`
    /// for every other workload. Appended for the positional retained-record
    /// wire.
    #[serde(default)]
    pub agent: Option<Box<AgentRecordFields>>,
    /// Whether this request's selected endpoint can produce output tokens.
    /// This is request-local eligibility when the producer declares it, not an
    /// output-token observation: mixed-profile HTTP runs narrow their run-level
    /// union with it, while other producers retain their observer's run default.
    /// `None` means the record's producer did not stamp eligibility (for example
    /// `RecordIngest::minimal` builders), so the ingesting run's capabilities
    /// apply unnarrowed. Appended for the positional retained-record wire.
    #[serde(default)]
    pub produces_tokens: Option<bool>,
    /// True when a loop scenario sent this request for load, not for
    /// measurement (oracle `MetricRecordMetadata.outside_slice`). The record
    /// is still exported per record, but kept out of every metric aggregate.
    /// Appended for the positional retained-record wire.
    #[serde(default)]
    pub outside_slice: bool,
    /// The loop lane whose measured slice holds this request (oracle
    /// `MetricRecordMetadata.slice_lane`); `None` outside a slice. Aggregate
    /// rates divide by the mean span of these lanes. Appended for the
    /// positional retained-record wire.
    #[serde(default)]
    pub slice_lane: Option<u32>,
    /// The request was sent with a one-token generation override, as a
    /// priming request is (oracle `ParsedResponseRecord.asked_for_one_token`):
    /// a reasoning parser may hold that token back, so a reply without content
    /// is still a valid answer. See [`Self::answered`]. Appended for the
    /// positional retained-record wire.
    #[serde(default)]
    pub asked_for_one_token: bool,
}

/// Planned agent-workload facts one `generated_agent` request carries into its
/// record.
///
/// Every field is optional; record rows omit an absent field. The struct rides
/// the positional retained-record wire inside [`RecordIngest`], so fields are
/// append-only and carry no `skip_serializing_if`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRecordFields {
    /// `main`, `subagent` or `compaction`, by the oracle's request-class rule.
    #[serde(default)]
    pub request_class: Option<String>,
    /// Logical compaction operation this attempt belongs to.
    #[serde(default)]
    pub compaction_operation_id: Option<String>,
    /// Physical attempt number within the compaction operation.
    #[serde(default)]
    pub compaction_attempt: Option<u64>,
    /// `no_mutation_aborted`, `apply_once` or `duplicate_noop`.
    #[serde(default)]
    pub compaction_expected_effect: Option<String>,
    /// What triggered the request, for example a new user prompt.
    #[serde(default)]
    pub input_trigger: Option<String>,
    /// Classes of the planned tool events that precede the request.
    #[serde(default)]
    pub tool_classes: Option<Vec<String>>,
    /// Planned prompt length in tokens, beside the server-reported count.
    #[serde(default)]
    pub planned_input_tokens: Option<u64>,
    /// Planned completion budget in tokens; the plan-fidelity gate compares
    /// the reported completion usage against it. Not projected to rows.
    #[serde(default)]
    pub planned_output_tokens: Option<u64>,
    /// Whether any planned dependency of the request failed and released it
    /// under the `continue` failure policy.
    #[serde(default)]
    pub predecessor_failed: Option<bool>,
}

impl AgentRecordFields {
    /// Whether the plan expects this request to be aborted before it mutates
    /// anything.
    pub fn is_planned_abort(&self) -> bool {
        self.compaction_expected_effect.as_deref() == Some("no_mutation_aborted")
    }
}

/// Plan-fidelity tallies over every ingested request that carries planned
/// agent-workload facts (`RecordIngest::agent`).
///
/// The `--plan-fidelity-gate` fails a run when any violation count is nonzero.
/// Requests without agent facts are not counted. The tally is not a row: it
/// survives sketch-mode row clearing, sums across store merges, and travels
/// with a shipped worker-group store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanFidelityTally {
    /// Requests that carried planned agent facts.
    #[serde(default)]
    pub planned_requests: u64,
    /// Requests that were not planned aborts and ended errored or cancelled.
    #[serde(default)]
    pub failed: u64,
    /// Successful requests whose reported completion usage differs from the
    /// planned output budget.
    #[serde(default)]
    pub usage_mismatch: u64,
    /// Successful requests whose response reported no completion usage.
    #[serde(default)]
    pub usage_absent: u64,
    /// Planned aborts that did not end cancelled.
    #[serde(default)]
    pub planned_abort_not_aborted: u64,
    /// Planned sessions whose first request was sent (agent-fact records at
    /// per-session turn index 0, whatever their outcome). Not a gate
    /// condition: the graph report's `sessions_started`. Appended for the
    /// positional store wire.
    #[serde(default)]
    pub sessions_started: u64,
}

impl PlanFidelityTally {
    /// Counts one ingested profiling record; records without agent facts and
    /// warmup records are ignored.
    pub fn observe(&mut self, record: &RecordIngest) {
        let Some(agent) = record.agent.as_deref() else {
            return;
        };
        // Warmup trees are excluded from results, so they neither start a
        // reported session nor answer to the gate.
        if record.phase != Phase::Profiling {
            return;
        }
        self.planned_requests += 1;
        if record.turn_index == 0 {
            self.sessions_started += 1;
        }
        if agent.is_planned_abort() {
            // A fired abort is not `canceled`: it settles as a `Failed` 499, so
            // `canceled` alone would report every successful abort as a
            // violation and leave the gate unable to tell a fired abort from an
            // unfired one.
            if !record.cancellation_fired() {
                self.planned_abort_not_aborted += 1;
            }
            return;
        }
        if record.errored || record.canceled {
            self.failed += 1;
            return;
        }
        match record.usage.completion_tokens {
            None => self.usage_absent += 1,
            Some(reported) if agent.planned_output_tokens != Some(reported) => {
                self.usage_mismatch += 1;
            }
            Some(_) => {}
        }
    }

    /// Adds another store's tally.
    pub fn merge(&mut self, other: &Self) {
        self.planned_requests = self.planned_requests.saturating_add(other.planned_requests);
        self.failed = self.failed.saturating_add(other.failed);
        self.usage_mismatch = self.usage_mismatch.saturating_add(other.usage_mismatch);
        self.usage_absent = self.usage_absent.saturating_add(other.usage_absent);
        self.planned_abort_not_aborted = self
            .planned_abort_not_aborted
            .saturating_add(other.planned_abort_not_aborted);
        self.sessions_started = self.sessions_started.saturating_add(other.sessions_started);
    }

    /// The gate's verdict: `None` when every planned request matched its plan,
    /// otherwise a one-line description of every violated condition.
    ///
    /// Callers ask only when the gate is enabled. A tally that observed no
    /// planned profiling request judged nothing, so it fails closed rather
    /// than report a vacuous pass: a run that sent no planned request (or a
    /// source whose records carry no agent facts) has not held its plan.
    pub fn violation(&self) -> Option<String> {
        if self.planned_requests == 0 {
            return Some(
                "plan-fidelity gate failed: no planned profiling request was observed, so the \
                 gate judged nothing"
                    .to_owned(),
            );
        }
        let mut parts = Vec::new();
        if self.failed > 0 {
            parts.push(format!("{} request(s) failed", self.failed));
        }
        if self.usage_mismatch > 0 {
            parts.push(format!(
                "{} successful request(s) reported completion usage different from the planned output budget",
                self.usage_mismatch
            ));
        }
        if self.usage_absent > 0 {
            parts.push(format!(
                "{} successful request(s) reported no completion usage",
                self.usage_absent
            ));
        }
        if self.planned_abort_not_aborted > 0 {
            parts.push(format!(
                "{} planned abort(s) did not end aborted",
                self.planned_abort_not_aborted
            ));
        }
        (!parts.is_empty()).then(|| {
            format!(
                "plan-fidelity gate failed over {} planned request(s): {}",
                self.planned_requests,
                parts.join("; ")
            )
        })
    }
}

impl RecordIngest {
    /// Whether the client cancellation for this request actually fired.
    ///
    /// `canceled` alone does not answer this. The HTTP boundary settles a
    /// post-send client cancellation as `Failed` — a 499
    /// `RequestCancellationError` — so a planned abort that fired correctly
    /// carries `canceled == false` and `errored == true`; only a task or phase
    /// abort settles as `Canceled`. `cancellation_observed_ns` is the
    /// transport-observed cancellation instant, recorded independently of the
    /// terminal classification, so it is the evidence that survives.
    ///
    /// Every consumer that asks "did the cancellation fire?" must use this
    /// rather than `canceled`, or a fired abort and an unfired one become
    /// indistinguishable.
    #[must_use]
    pub fn cancellation_fired(&self) -> bool {
        self.canceled || self.cancellation_observed_ns.is_some()
    }

    /// Whether this row is a planned abort whose own deadline fired, and so an
    /// expected plan outcome rather than a failure.
    ///
    /// Both halves are required. Intent alone (`agent.is_planned_abort`) would
    /// excuse an abort-bearing attempt that failed for some other reason — a
    /// 500, a reset, a timeout that beat the planned deadline — and drop a real
    /// failure silently. Evidence alone (`cancellation_fired`) would excuse a
    /// phase cancellation, which settles a row exactly as the plan's own abort
    /// does. `generated_agent` refuses `phase.common.cancellation` outright for
    /// that reason, and this predicate keeps the two apart where a record is
    /// all that is left to judge by.
    ///
    /// The row is still `Failed`: it is outside latency and throughput like any
    /// errored row, and the live heartbeat projections drop it as well, so it
    /// is not reported as an unsuccessful return there either. What it is not is
    /// an *error count* — the calls that account errors exclude it and count it
    /// separately as a planned abort.
    ///
    /// One conflation remains, and it is deliberate: a planned-abort row that
    /// a run-level teardown cancelled — an operator cancellation, a phase grace
    /// expiry or a task abort reaching it while its own deadline was still
    /// pending — settles `canceled` and is credited here as fired too. The
    /// record carries neither the planned deadline nor which cancellation won,
    /// so the two cannot be told apart from it. Ordinary profile-duration
    /// expiry does not cancel these rows. An operator-cancelled run is not
    /// judged by the plan-fidelity gate at all, because cancellation outranks
    /// it; a grace expiry or task abort can still credit such a row as a fired
    /// abort, so the gate cannot report it as a planned abort that did not
    /// fire.
    ///
    /// This rule agrees with the executor's `planned_abort_won` (which also
    /// requires the plan's own deadline to be the one that fired) only because
    /// no competing per-request deadline can exist on a generated_agent row:
    /// the request-cancellation policy is the only other source of one, and
    /// `validate_generated_agent` refuses `phase.common.cancellation` for this
    /// source for exactly that reason. Loosening that refusal would let a
    /// policy cancellation be credited here as the plan's own abort.
    #[must_use]
    pub fn planned_abort_fired(&self) -> bool {
        self.agent
            .as_deref()
            .is_some_and(AgentRecordFields::is_planned_abort)
            && self.cancellation_fired()
    }

    /// Translates absolute timestamps to another run origin, leaving durations unchanged.
    /// Returns `None` if any timestamp would overflow, without changing the record.
    pub fn shift_timeline(&mut self, delta_ns: i64) -> Option<()> {
        if delta_ns == 0 {
            return Some(());
        }
        let mut timestamps = [
            Some(self.start_ns),
            Some(self.end_ns),
            self.last_content_ns,
            self.admit_ns,
            self.credit_drop_ns,
            self.first_token_ns,
            self.second_token_ns,
            self.first_output_token_ns,
            self.last_token_ns,
            self.cancellation_observed_ns,
        ];
        for timestamp in timestamps.iter_mut().flatten() {
            *timestamp = timestamp.checked_add(delta_ns)?;
        }
        if let Some(trace) = &mut self.trace_data {
            trace.trace.shift_timeline(delta_ns)?;
        }
        self.start_ns = timestamps[0]?;
        self.end_ns = timestamps[1]?;
        self.last_content_ns = timestamps[2];
        self.admit_ns = timestamps[3];
        self.credit_drop_ns = timestamps[4];
        self.first_token_ns = timestamps[5];
        self.second_token_ns = timestamps[6];
        self.first_output_token_ns = timestamps[7];
        self.last_token_ns = timestamps[8];
        self.cancellation_observed_ns = timestamps[9];
        for (tag, value) in &mut self.metric_overrides {
            if matches!(
                *tag,
                MetricTagId::MinRequestTimestamp | MetricTagId::MaxResponseTimestamp
            ) && let Some(raw) = value.as_f64()
            {
                *value = MetricValue::Finite(raw + delta_ns as f64);
            }
        }
        Some(())
    }

    /// Builds the minimal record used by column-store tests.
    pub fn minimal(start_ns: i64, end_ns: i64, phase: Phase) -> Self {
        Self {
            request_index: None,
            global_dispatch_index: None,
            correlation_id: format!("record-{start_ns}-{end_ns}"),
            session_num: 0,
            turn_index: 0,
            worker_id: None,
            worker_assignment_index: None,
            conversation_id: None,
            dimensions: ModelEndpoint::default(),
            transport: TransportRouteMetadata::default(),
            phase,
            phase_index: None,
            phase_name: None,
            phase_kind: None,
            profiling_index: None,
            start_ns,
            end_ns,
            last_content_ns: None,
            admit_ns: None,
            credit_drop_ns: None,
            first_token_ns: None,
            second_token_ns: None,
            first_output_token_ns: None,
            last_token_ns: None,
            token_frame_count: 0,
            gaps_ns: Vec::new(),
            errored: false,
            canceled: false,
            unabsorbed_abort: false,
            error_details: None,
            tokens: TokenCounts::default(),
            usage: UsageMetrics::default(),
            http: RequestTrace::default(),
            audio_duration_s: None,
            num_images: None,
            video_inference_seconds: None,
            video_peak_memory_mb: None,
            tool_call_count: None,
            tool_payload_tokens: None,
            metric_overrides: Vec::new(),
            spec_decode_acceptance: None,
            spec_decode_zero_step: false,
            load_report: None,
            is_prewarm: false,
            context_overflow: false,
            source_kind: None,
            replay_source: None,
            context_overflow_skip: false,
            agent_depth: 0,
            parent_correlation_id: None,
            root_correlation_id: None,
            synthesized_pre_transport: false,
            trace_data: None,
            cache_bust_marker: None,
            cache_bust_target: None,
            cancellation_observed_ns: None,
            agent: None,
            produces_tokens: None,
            outside_slice: false,
            slice_lane: None,
            asked_for_one_token: false,
        }
    }

    /// Whether the request delivered a valid answer as far as content goes: a
    /// content frame arrived, or it asked for one token, which a reasoning
    /// parser may hold back (oracle `ParsedResponseRecord.valid`'s content
    /// clause). The single content predicate behind `Outcome::Empty`, the
    /// store's content-presence column and the effective-latency mask.
    pub fn answered(&self) -> bool {
        self.first_token_ns.is_some() || self.last_content_ns.is_some() || self.asked_for_one_token
    }

    /// Whether request and retained response timestamps satisfy the oracle's
    /// monotonic measurement domain, translated to run-origin-relative time.
    ///
    /// The reference checks absolute `perf_counter` values (`0 <= start <
    /// end`, every response `> 0`), which a real clock never leaves equal or
    /// zero. Here the origin is `0` and a virtual clock can complete a request
    /// with zero latency (`dry_run` with `ttft_ms` and `itl_ms` of `0`): a
    /// response at the origin and `start == end` are therefore valid, while a
    /// negative timestamp or an end before the start is not.
    pub fn has_valid_timestamps(&self) -> bool {
        self.start_ns >= 0
            && self.start_ns <= self.end_ns
            && self.end_ns < i64::MAX
            && [
                self.first_token_ns,
                self.second_token_ns,
                self.first_output_token_ns,
                self.last_content_ns,
            ]
            .into_iter()
            .flatten()
            .all(|timestamp| (0..i64::MAX).contains(&timestamp))
    }

    /// Typed invalid-result details for a timestamp domain violation.
    pub fn invalid_timestamp_error(&self) -> Option<ErrorDetails> {
        if self.has_valid_timestamps() {
            return None;
        }
        let note = if !(0..i64::MAX).contains(&self.start_ns) {
            format!("Start perf ns timestamp is invalid: {}", self.start_ns)
        } else if self.end_ns < self.start_ns || self.end_ns == i64::MAX {
            format!("End perf ns timestamp is invalid: {}", self.end_ns)
        } else {
            let timestamp = [
                self.first_token_ns,
                self.second_token_ns,
                self.first_output_token_ns,
                self.last_content_ns,
            ]
            .into_iter()
            .flatten()
            .find(|timestamp| !(0..i64::MAX).contains(timestamp))?;
            format!("Response perf ns timestamp is invalid: {timestamp}")
        };
        Some(ErrorDetails::invalid_timestamps(note))
    }

    /// Populate the frame-derived timing fields from an arrival-timestamp vector.
    ///
    /// For producers that observe chunk arrivals directly instead of driving a
    /// [`Trace`] (benchmarks, fixtures, replay harnesses). One timestamp per
    /// content-bearing frame, never one per token. A non-monotonic vector
    /// discards the whole gap series, matching [`Trace::gaps`].
    pub fn set_token_arrivals(&mut self, arrivals: &[i64]) {
        self.first_token_ns = arrivals.first().copied();
        self.second_token_ns = arrivals.get(1).copied();
        self.last_token_ns = arrivals.last().copied();
        self.token_frame_count = arrivals.len() as u32;
        self.gaps_ns = gaps_from_arrivals(arrivals.iter().copied());
    }

    /// Last retained raw response instant on the run-relative clock.
    ///
    /// Usage-only messages and terminal protocol frames count as responses;
    /// transport closure is a separate event. Transports without raw response
    /// timing fall back to last content, then transport terminal.
    pub fn last_response_end_ns(&self) -> i64 {
        self.http
            .last_response_end_ns(self.start_ns, self.last_content_ns, self.end_ns)
    }

    /// Resolve the producer's reference metadata end on the run clock.
    ///
    /// An explicit zero offset preserves a start fallback. Producers without
    /// a separate observation retain their declared record-end projection.
    /// An overflowing observation stays unavailable rather than wrapping.
    pub fn agentx_metadata_end_ns(&self) -> Option<i64> {
        match self.http.agentx_metadata_end_offset_ns {
            Some(offset) => self.start_ns.checked_add(offset),
            None => Some(self.last_response_end_ns()),
        }
    }

    /// Returns request latency in nanoseconds.
    ///
    /// Ends at the last response that carried meaningful content
    /// (`last_content_ns`), matching Python's
    /// `record.content_responses[-1].perf_ns` boundary, rather than the raw
    /// transport terminal (`end_ns`), which can include a trailing
    /// usage-only chunk or `[DONE]` frame. Falls back to `end_ns` when no
    /// response ever carried content.
    pub fn latency_ns(&self) -> i64 {
        self.last_content_ns.unwrap_or(self.end_ns) - self.start_ns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::measure::ErrorDetails;
    use crate::model::exchange::measure::ErrorKind;
    use crate::model::exchange::measure::TraceData;
    use crate::model::metrics::window::Phase;
    use std::collections::BTreeMap;

    /// The requested output length is a request field, not an allocation
    /// bound: reserving it verbatim panicked with `capacity overflow` before a
    /// single frame arrived. The log must still grow past the cap.
    #[test]
    fn an_unrepresentable_frame_hint_is_not_reserved_verbatim() {
        use crate::fsio::quantity::Ts;
        use crate::model::exchange::endpoint_models::FrameKind;

        // 10^18 frames of `Frame` is far past `isize::MAX` bytes, which is
        // exactly what `Vec::with_capacity` refuses to reserve.
        let authored = 1_000_000_000_000_000_000_usize;
        let mut trace = Trace::with_frame_capacity(authored);
        assert!(
            trace.frames.capacity() <= MAX_PREALLOCATED_FRAMES,
            "the authored length is a hint, not a reservation; capacity was {}",
            trace.frames.capacity()
        );

        // Growth past the cap is unaffected: the log is not truncated.
        for index in 0..(MAX_PREALLOCATED_FRAMES + 8) {
            trace.push_frame(Ts(index as i64), FrameKind::TokenEmission, 1, 0);
        }
        assert_eq!(trace.frames.len(), MAX_PREALLOCATED_FRAMES + 8);
    }

    /// [`Trace::summarize`] is a one-walk refactor of the individual accessors:
    /// every field must equal what the accessor it replaces returns.
    #[test]
    fn trace_summarize_matches_individual_accessors() {
        use crate::fsio::quantity::Ts;
        use crate::model::exchange::endpoint_models::FrameKind;

        let traces: [&[(FrameKind, i64, u64, u64)]; 5] = [
            &[],
            &[(FrameKind::Metadata, 10, 0, 0)],
            &[(FrameKind::TokenEmission, 10, 0, 0)],
            &[
                (FrameKind::Null, 5, 0, 0),
                (FrameKind::TokenEmission, 10, 0, 0),
                (FrameKind::TokenEmission, 20, 3, 0),
                (FrameKind::Metadata, 25, 0, 0),
                (FrameKind::TokenEmission, 40, 2, 1),
            ],
            // A non-monotonic arrival discards the whole gap series.
            &[
                (FrameKind::TokenEmission, 10, 1, 0),
                (FrameKind::TokenEmission, 30, 1, 0),
                (FrameKind::TokenEmission, 20, 1, 0),
                (FrameKind::TokenEmission, 50, 1, 0),
            ],
        ];
        for frames in traces {
            let mut trace = Trace::with_frame_capacity(frames.len());
            for &(kind, at, output, reasoning) in frames {
                trace.push_frame(Ts(at), kind, output, reasoning);
            }
            let summary = trace.summarize();
            assert_eq!(summary.first_token_ns, trace.first_token_ns());
            assert_eq!(summary.second_token_ns, trace.second_token_ns());
            assert_eq!(summary.first_output_token_ns, trace.first_output_token_ns());
            assert_eq!(summary.last_token_ns, trace.last_token_ns());
            assert_eq!(summary.token_frame_count, trace.token_frame_count());
            assert_eq!(summary.gaps_ns, trace.gaps());
            assert_eq!(summary.output_tokens, trace.output_tokens());
            assert_eq!(summary.reasoning_tokens, trace.reasoning_tokens());
        }
    }

    #[test]
    fn reference_metadata_end_preserves_zero_wire_and_rebased_presence() {
        let mut record = RecordIngest::minimal(100, 150, Phase::Profiling);
        record.last_content_ns = Some(120);
        record.http.last_response_ns = Some(30);
        assert_eq!(record.agentx_metadata_end_ns(), Some(130));
        record.http.agentx_metadata_end_offset_ns = Some(0);
        assert_eq!(record.agentx_metadata_end_ns(), Some(100));
        assert_eq!(record.last_response_end_ns(), 130);
        let wire = rmp_serde::to_vec(&record).unwrap();
        let mut restored: RecordIngest = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(restored.agentx_metadata_end_ns(), Some(100));
        restored.shift_timeline(10).unwrap();
        assert_eq!(restored.http.agentx_metadata_end_offset_ns, Some(0));
        assert_eq!(restored.agentx_metadata_end_ns(), Some(110));
        assert_eq!(restored.last_response_end_ns(), 140);
        restored.http.agentx_metadata_end_offset_ns = None;
        assert_eq!(restored.agentx_metadata_end_ns(), Some(140));
    }

    #[test]
    fn reference_metadata_end_overflow_is_unavailable_not_wrapped() {
        for (start, offset) in [(i64::MAX, 1), (i64::MIN, -1)] {
            let mut record = RecordIngest::minimal(start, start, Phase::Profiling);
            record.http.agentx_metadata_end_offset_ns = Some(offset);
            assert_eq!(record.agentx_metadata_end_ns(), None);
        }
    }

    #[test]
    fn retained_record_wire_preserves_original_source_coordinates() {
        let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
        record.turn_index = 0;
        record.replay_source = Some(crate::model::exchange::replay_source::ReplaySource {
            trace_id: "original-trace".into(),
            outer_index: 17,
            inner_index: Some(9),
            kind: "weka_subagent".into(),
        });
        let wire = rmp_serde::to_vec(&record).unwrap();
        let restored: RecordIngest = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(restored.replay_source, record.replay_source);
        assert_eq!(restored.turn_index, 0);
    }

    #[test]
    fn shift_timeline_moves_all_absolute_fields_and_preserves_durations() {
        let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
        record.admit_ns = Some(1);
        record.credit_drop_ns = Some(2);
        record.last_content_ns = Some(90);
        record.first_output_token_ns = Some(30);
        record.set_token_arrivals(&[20, 40, 90]);
        record.http.duration_ns = Some(90);
        record.http.stream_setup_ns = Some(10);
        record.trace_data = Some(Box::new(RichTraceData {
            trace: TraceData {
                request_send_start_ns: Some(10),
                response_receive_end_ns: Some(100),
                response_chunks: vec![(90, 7)],
                ..TraceData::default()
            },
            ..RichTraceData::default()
        }));
        record.metric_overrides = vec![
            (MetricTagId::MinRequestTimestamp, MetricValue::Finite(10.0)),
            (MetricTagId::RequestLatency, MetricValue::Finite(80.0)),
        ];
        let before = record.clone();
        record.shift_timeline(500).unwrap();
        assert_eq!((record.start_ns, record.end_ns), (510, 600));
        assert_eq!(record.admit_ns, Some(501));
        assert_eq!(record.credit_drop_ns, Some(502));
        assert_eq!(record.last_content_ns, Some(590));
        assert_eq!(record.first_token_ns, Some(520));
        assert_eq!(record.second_token_ns, Some(540));
        assert_eq!(record.first_output_token_ns, Some(530));
        assert_eq!(record.last_token_ns, Some(590));
        let trace = &record.trace_data.as_ref().unwrap().trace;
        assert_eq!(trace.request_send_start_ns, Some(510));
        assert_eq!(trace.response_receive_end_ns, Some(600));
        assert_eq!(trace.response_chunks, vec![(590, 7)]);
        assert_eq!(record.gaps_ns, before.gaps_ns);
        assert_eq!(record.http, before.http);
        assert_eq!(record.latency_ns(), before.latency_ns());
        assert_eq!(record.metric_overrides[0].1, MetricValue::Finite(510.0));
        assert_eq!(record.metric_overrides[1].1, before.metric_overrides[1].1);
        let before_overflow = record.clone();
        assert_eq!(record.shift_timeline(i64::MAX), None);
        assert_eq!(record, before_overflow);
    }

    #[test]
    fn shift_timeline_shifts_observed_cancellation_and_keeps_absence() {
        // Guard: the observed cancellation instant is an absolute
        // run-origin-relative timestamp, so a timeline rebase shifts it like
        // every other absolute field; an absent observation stays absent (no
        // instant is invented).
        let mut observed = RecordIngest::minimal(10, 100, Phase::Profiling);
        observed.cancellation_observed_ns = Some(40);
        observed.shift_timeline(500).unwrap();
        assert_eq!(observed.cancellation_observed_ns, Some(540));

        let mut absent = RecordIngest::minimal(10, 100, Phase::Profiling);
        absent.shift_timeline(500).unwrap();
        assert_eq!(absent.cancellation_observed_ns, None);

        observed.cancellation_observed_ns = Some(i64::MAX);
        let before = observed.clone();
        assert_eq!(observed.shift_timeline(1), None);
        assert_eq!(observed, before);
    }

    #[test]
    fn agent_record_fields_survive_the_positional_wire_and_an_older_tail() {
        let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
        record.agent = Some(Box::new(AgentRecordFields {
            request_class: Some("compaction".into()),
            compaction_operation_id: Some("op-1".into()),
            compaction_attempt: Some(2),
            compaction_expected_effect: Some("no_mutation_aborted".into()),
            input_trigger: Some("user_prompt".into()),
            tool_classes: Some(vec!["read".into(), "bash".into()]),
            planned_input_tokens: Some(512),
            planned_output_tokens: Some(64),
            predecessor_failed: Some(false),
        }));
        assert!(record.agent.as_ref().unwrap().is_planned_abort());
        let bytes = rmp_serde::to_vec(&record).unwrap();
        let restored: RecordIngest = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(restored, record);
        let mut fields: Vec<serde_json::Value> = rmp_serde::from_slice(&bytes).unwrap();
        // Remove the newer produces_tokens and slice/priming tails, then the
        // agent-record tail, to simulate the positional shape that predates
        // them.
        fields.truncate(fields.len() - SLICE_TAIL_FIELDS - 2);
        let old_shape = rmp_serde::to_vec(&fields).unwrap();
        let restored: RecordIngest = rmp_serde::from_slice(&old_shape).unwrap();
        assert_eq!(restored.agent, None);
    }

    /// `outside_slice`, `slice_lane` and `asked_for_one_token` trail the
    /// positional wire.
    const SLICE_TAIL_FIELDS: usize = 3;

    #[test]
    fn slice_and_priming_tail_survives_the_positional_wire_and_an_older_tail() {
        let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
        record.outside_slice = true;
        record.slice_lane = Some(7);
        record.asked_for_one_token = true;
        let bytes = rmp_serde::to_vec(&record).unwrap();
        let restored: RecordIngest = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(restored, record);
        let mut fields: Vec<serde_json::Value> = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(
            fields.split_off(fields.len() - SLICE_TAIL_FIELDS),
            vec![
                serde_json::json!(true),
                serde_json::json!(7),
                serde_json::json!(true)
            ]
        );
        let old_shape = rmp_serde::to_vec(&fields).unwrap();
        let restored: RecordIngest = rmp_serde::from_slice(&old_shape).unwrap();
        assert!(!restored.outside_slice);
        assert_eq!(restored.slice_lane, None);
        assert!(!restored.asked_for_one_token);
    }

    #[test]
    fn plan_fidelity_tally_counts_each_gate_condition_and_ignores_unplanned_records() {
        let planned = |effect: Option<&str>| {
            let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
            record.agent = Some(Box::new(AgentRecordFields {
                compaction_expected_effect: effect.map(str::to_owned),
                planned_output_tokens: Some(8),
                ..AgentRecordFields::default()
            }));
            record
        };
        let mut tally = PlanFidelityTally::default();
        // Unplanned records are invisible to the gate.
        tally.observe(&RecordIngest::minimal(10, 100, Phase::Profiling));
        assert_eq!(tally, PlanFidelityTally::default());
        // ...so a run of them judged nothing and the gate fails closed.
        assert!(
            tally
                .violation()
                .is_some_and(|message| message.contains("no planned profiling request")),
            "{:?}",
            tally.violation()
        );
        let mut warmup = planned(None);
        warmup.phase = Phase::Warmup;
        warmup.errored = true;
        tally.observe(&warmup);
        assert_eq!(tally, PlanFidelityTally::default());

        let mut matched = planned(None);
        matched.usage.completion_tokens = Some(8);
        // Only a session's first request (turn 0) counts as a session start.
        matched.turn_index = 1;
        tally.observe(&matched);
        assert_eq!(tally.violation(), None);

        let mut mismatched = planned(None);
        mismatched.usage.completion_tokens = Some(1);
        tally.observe(&mismatched);
        tally.observe(&planned(None)); // no usage at all
        let mut failed = planned(None);
        failed.errored = true;
        tally.observe(&failed);
        // A fired abort, in the shape the HTTP boundary actually settles it:
        // a post-send client cancellation is a `Failed` 499, so `errored` is
        // true and `canceled` is false. `cancellation_observed_ns` is the
        // transport-observed instant and is what proves it fired. Counting
        // this as a violation would report every successful abort as a gate
        // failure.
        let mut fired = planned(Some("no_mutation_aborted"));
        fired.errored = true;
        fired.cancellation_observed_ns = Some(50);
        tally.observe(&fired);
        // A task or phase abort settles as `Canceled` instead. Both are fired;
        // neither is a violation.
        let mut canceled = planned(Some("no_mutation_aborted"));
        canceled.canceled = true;
        tally.observe(&canceled);
        // An abort that never fired is the violation the gate exists to catch.
        tally.observe(&planned(Some("no_mutation_aborted")));

        let expected = PlanFidelityTally {
            planned_requests: 7,
            failed: 1,
            usage_mismatch: 1,
            usage_absent: 1,
            planned_abort_not_aborted: 1,
            sessions_started: 6,
        };
        assert_eq!(tally, expected);
        let mut merged = PlanFidelityTally::default();
        merged.merge(&tally);
        merged.merge(&tally);
        assert_eq!(merged.failed, 2);
        assert_eq!(merged.planned_requests, 14);
        assert_eq!(merged.sessions_started, 12);
        let message = tally.violation().expect("violations");
        assert!(message.contains("1 request(s) failed"), "{message}");
        assert!(message.contains("no completion usage"), "{message}");
        assert!(message.contains("planned abort"), "{message}");
    }

    /// The gate reports every condition it found, in a fixed order, with the
    /// request-outcome failure first. A failed request is the cause a user
    /// acts on; a message that buried it behind a usage mismatch would send
    /// them looking in the wrong place.
    #[test]
    fn the_violation_message_classifies_the_request_outcome_first() {
        let tally = PlanFidelityTally {
            planned_requests: 4,
            failed: 3,
            usage_mismatch: 2,
            usage_absent: 1,
            planned_abort_not_aborted: 5,
            sessions_started: 0,
        };
        let message = tally.violation().expect("violations");
        assert!(
            message.starts_with("plan-fidelity gate failed over 4 planned request(s): "),
            "{message}"
        );
        let mut at = 0;
        for part in [
            "3 request(s) failed",
            "2 successful request(s) reported completion usage different from the planned output budget",
            "1 successful request(s) reported no completion usage",
            "5 planned abort(s) did not end aborted",
        ] {
            let found = message[at..]
                .find(part)
                .unwrap_or_else(|| panic!("{part:?} is missing or out of order: {message}"));
            at += found + part.len();
        }

        // One condition alone reports only itself: the join is the whole
        // classification, not a fixed preamble that always names four causes.
        let only_failed = PlanFidelityTally {
            planned_requests: 2,
            failed: 1,
            ..PlanFidelityTally::default()
        };
        assert_eq!(
            only_failed.violation().expect("violations"),
            "plan-fidelity gate failed over 2 planned request(s): 1 request(s) failed"
        );

        // A tally with nothing wrong reports nothing, so the gate does not
        // fail a run that held its plan.
        let held = PlanFidelityTally {
            planned_requests: 3,
            sessions_started: 1,
            ..PlanFidelityTally::default()
        };
        assert!(held.violation().is_none());
        // An empty tally judged nothing; that is a failure, not a pass.
        assert_eq!(
            PlanFidelityTally::default().violation().as_deref(),
            Some(
                "plan-fidelity gate failed: no planned profiling request was observed, so the \
                 gate judged nothing"
            )
        );
    }

    #[test]
    fn missing_cancellation_observation_tail_decodes_as_absent() {
        let mut record = RecordIngest::minimal(10, 100, Phase::Profiling);
        record.cancellation_observed_ns = Some(40);
        let bytes = rmp_serde::to_vec(&record).unwrap();
        let mut fields: Vec<serde_json::Value> = rmp_serde::from_slice(&bytes).unwrap();
        // The produces_tokens and slice/priming tails follow the cancellation
        // observation; remove them to simulate the shape before both. The
        // agent-record field remains for the assertion below.
        fields.truncate(fields.len() - SLICE_TAIL_FIELDS - 1);
        assert_eq!(fields.pop(), Some(serde_json::Value::Null));
        assert_eq!(fields.pop(), Some(serde_json::json!(40)));
        let old_shape = rmp_serde::to_vec(&fields).unwrap();
        let restored: RecordIngest = rmp_serde::from_slice(&old_shape).unwrap();
        record.cancellation_observed_ns = None;
        assert_eq!(restored, record);
    }

    #[test]
    fn server_error_input_survives_json_and_positional_retained_record_round_trips() {
        for server_error_input in [None, Some(0), Some(5)] {
            let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
            record.errored = true;
            record.tokens.input = Some(5);
            record.tokens.server_error_input = server_error_input;
            let json = serde_json::to_value(&record).unwrap();
            assert_eq!(
                serde_json::from_value::<RecordIngest>(json).unwrap(),
                record
            );
            let encoded = rmp_serde::to_vec(&vec![record.clone()]).unwrap();
            let decoded: Vec<RecordIngest> = rmp_serde::from_slice(&encoded).unwrap();
            assert_eq!(decoded, vec![record]);
        }
    }

    #[test]
    fn server_error_input_defaults_absent_in_self_describing_records() {
        let record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        let mut json = serde_json::to_value(&record).unwrap();
        json["tokens"]
            .as_object_mut()
            .unwrap()
            .remove("server_error_input");
        let restored: RecordIngest = serde_json::from_value(json).unwrap();
        assert!(restored.tokens.server_error_input.is_none());
    }

    #[test]
    fn produces_tokens_survives_json_and_positional_retained_record_round_trips() {
        for produces_tokens in [None, Some(false), Some(true)] {
            let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
            record.produces_tokens = produces_tokens;
            let json = serde_json::to_value(&record).unwrap();
            assert_eq!(
                serde_json::from_value::<RecordIngest>(json).unwrap(),
                record
            );
            let encoded = rmp_serde::to_vec(&vec![record.clone()]).unwrap();
            let decoded: Vec<RecordIngest> = rmp_serde::from_slice(&encoded).unwrap();
            assert_eq!(decoded, vec![record]);
        }
    }

    #[test]
    fn produces_tokens_defaults_absent_in_self_describing_records() {
        let record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        let mut json = serde_json::to_value(&record).unwrap();
        json.as_object_mut().unwrap().remove("produces_tokens");
        let restored: RecordIngest = serde_json::from_value(json).unwrap();
        assert_eq!(restored.produces_tokens, None);
    }

    #[test]
    fn error_details_field_survives_round_trip() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails {
            kind: ErrorKind::Decode,
            code: None,
            message: "failed to parse JSON body".to_string(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        let json = serde_json::to_value(&record).expect("serialize");
        let restored: RecordIngest = serde_json::from_value(json).expect("deserialize");
        assert_eq!(
            restored.error_details.as_ref().unwrap().kind,
            ErrorKind::Decode
        );
        assert_eq!(
            restored.error_details.as_ref().unwrap().message,
            "failed to parse JSON body"
        );
    }

    #[test]
    fn trace_data_field_survives_positional_rmp_round_trip() {
        // RecordsShardPartition ships Vec<RecordIngest> as a bare positional
        // array via rmp_serde; the append-only trace_data field must round-trip
        // through that encoding with every nested fact intact.
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        let mut trace = TraceData {
            request_send_start_ns: Some(100),
            request_send_end_ns: Some(160),
            response_receive_start_ns: Some(400),
            response_receive_end_ns: Some(900),
            response_status_code: Some(200),
            request_chunks_count: 1,
            request_bytes_total: 512,
            response_chunks: vec![(400, 32), (900, 64)],
            local_ip: Some("127.0.0.1".to_string()),
            remote_port: Some(8080),
            ..TraceData::default()
        };
        trace.request_chunks.push((160, 512));
        record.trace_data = Some(Box::new(RichTraceData {
            trace,
            request_headers: Some(BTreeMap::from([
                ("authorization".to_string(), "<redacted>".to_string()),
                ("content-type".to_string(), "application/json".to_string()),
            ])),
            response_headers: Some(BTreeMap::from([(
                "content-type".to_string(),
                "text/event-stream".to_string(),
            )])),
        }));
        let encoded = rmp_serde::to_vec(&vec![record.clone()]).expect("rmp encode");
        let decoded: Vec<RecordIngest> = rmp_serde::from_slice(&encoded).expect("rmp decode");
        assert_eq!(decoded, vec![record]);
    }

    #[test]
    fn trace_data_defaults_absent_in_self_describing_decoders() {
        // Older JSON documents genuinely omit the new field; the default keeps
        // them decodable (the positional rmp path instead relies on every
        // worker group running the same binary).
        let record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        let mut json = serde_json::to_value(&record).expect("serialize");
        json.as_object_mut().unwrap().remove("trace_data");
        let restored: RecordIngest = serde_json::from_value(json).expect("deserialize");
        assert_eq!(restored.trace_data, None);
    }

    #[test]
    fn gaps_from_arrivals_discards_entire_series_on_non_monotonic_input() {
        // Python's InterChunkLatencyMetric raises on the first negative gap it
        // finds, which discards the whole per-record ICL list rather than
        // keeping the prefix computed before the inversion. Match that: a
        // non-monotonic arrival sequence anywhere in the series yields no
        // gaps at all, not a truncated partial series.
        assert_eq!(
            gaps_from_arrivals([10_000_000, 20_000_000, 15_000_000, 30_000_000]),
            Vec::<i64>::new()
        );
        // A monotonic series is unaffected.
        assert_eq!(
            gaps_from_arrivals([10_000_000, 20_000_000, 35_000_000]),
            vec![10_000_000, 15_000_000]
        );
    }
}
