// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a run and a record actually provide, and what each metric requires.
//!
//! A metric's `applies:` names the capabilities its value is only meaningful
//! under, and the store refuses the write when the run or the record does not
//! provide them. The failure this forecloses: the observer sets
//! `first_token_ns` on a non-streaming run's single whole-response frame, so
//! any guard that only asks "is there a first-token timestamp?" emits
//! `time_to_first_token` as the full request latency under a name that means
//! something else.

use bitflags::bitflags;

use crate::model::exchange::dispatch::TransportRoute;

use crate::model::metrics::ingest::RecordIngest;

bitflags! {
    /// Capabilities a run and one of its records provide.
    ///
    /// Run-level bits are fixed at bootstrap from the resolved config;
    /// record-level bits come from the record's own content.
    ///
    /// Endpoint output-token eligibility is separate from the actual record
    /// observation `RECORD_PRODUCED_TOKENS`. Eligibility alone must never stand
    /// in for evidence that one response produced tokens.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Capabilities: u32 {
        /// The run requested a streaming response. Run-level.
        const STREAMING = 1 << 0;
        /// This record produced at least one output token. Record-level.
        const RECORD_PRODUCED_TOKENS = 1 << 1;
        /// The run can account for input tokens, either by text tokenization
        /// or exact raw token IDs. Run-level eligibility; each selected request
        /// still admits only its applicable generic count values.
        const TOKENIZES_INPUT = 1 << 2;
        /// This record carried an endpoint `usage` block. Record-level.
        const USAGE = 1 << 3;
        /// The selected endpoint emits reasoning tokens. Run-level.
        ///
        /// An endpoint-support predicate, not a per-record fact: a metric that
        /// describes reasoning output is meaningful on a reasoning-capable
        /// endpoint whether or not one particular response reasoned. Deriving
        /// it per record would drop `time_to_first_output_token` from every
        /// response that happened not to produce reasoning tokens.
        const REASONING = 1 << 4;
        /// The run submits audio input. Run-level.
        const AUDIO_INPUT = 1 << 5;
        /// The run submits image input. Run-level.
        const IMAGE_INPUT = 1 << 6;
        /// The run produces video output. Run-level.
        const VIDEO_OUTPUT = 1 << 7;
        /// This record carried HTTP trace phases. Record-level.
        const HTTP_TRACE = 1 << 8;
        /// This record did not deliver what was asked of it -- it errored or
        /// was cancelled. Record-level.
        ///
        /// Deliberately not "errored" alone. The metrics gated on this describe
        /// a request that failed to deliver (`error_isl` counts the input
        /// tokens spent on one), and a cancelled request failed to deliver just
        /// as an errored one did.
        const UNSUCCESSFUL = 1 << 9;
        /// The run replays an absolutely-scheduled fixed trace, so offered
        /// send timestamps exist to compare against actual send time.
        /// Run-level.
        const FIXED_SCHEDULE = 1 << 10;
        /// The selected endpoint can produce output tokens. Run-level eligibility,
        /// not a per-record token-production observation; request-local
        /// `produces_tokens == Some(false)` removes it for that record.
        const OUTPUT_TOKENS = 1 << 11;
        /// This record's response was delivered over the WebSocket transport,
        /// the only transport that can report tool-call facts. Record-level.
        ///
        /// `tool_call_count` / `tool_payload_tokens` are defined against the
        /// Responses wire shape (`function_call` / `custom_tool_call` output
        /// items, `function_call_arguments.delta` payload frames) and are
        /// produced only by the WebSocket executor
        /// (the engine's websocket execution path). No HTTP Chat-Completions or
        /// gRPC KServe/Triton response carries that shape, so a record that was
        /// not delivered over the WebSocket transport advertises neither metric
        /// rather than a column that is always blank.
        const TOOL_CALLS = 1 << 12;
    }
}

impl Capabilities {
    /// Bits a record establishes for itself. Other bits are inherited from the
    /// run, except an explicit non-token record removes inherited OUTPUT_TOKENS.
    ///
    /// The native runtime resolves endpoint eligibility and modality bits from
    /// its frozen registry. Record observations remain independently derived.
    pub const RECORD_LEVEL: Self = Self::RECORD_PRODUCED_TOKENS
        .union(Self::USAGE)
        .union(Self::HTTP_TRACE)
        .union(Self::TOOL_CALLS)
        .union(Self::UNSUCCESSFUL);

    /// One record's capabilities: the run's, plus what this record shows, with
    /// `produces_tokens == Some(false)` removing inherited OUTPUT_TOKENS.
    pub fn of_record(run: Self, record: &RecordIngest) -> Self {
        let mut caps = run.difference(Self::RECORD_LEVEL);
        // "Produced tokens" is an observation, not a count: a record that
        // emitted a token has a first-token timestamp even when the run does
        // not tokenize output, and `tokens.output` is the counted output, which
        // several modes leave absent.
        if record.first_token_ns.is_some()
            || record.token_frame_count > 0
            || record.tokens.output.is_some_and(|tokens| tokens > 0)
        {
            caps |= Self::RECORD_PRODUCED_TOKENS;
        }
        // Presence, not "differs from zero": an endpoint that reported an
        // all-zero usage block did carry one, and comparing whole structs
        // against `default()` on the ingest path cannot tell those apart.
        if record.usage.is_present() {
            caps |= Self::USAGE;
        }
        if record.http.is_present() {
            caps |= Self::HTTP_TRACE;
        }
        // Only the WebSocket executor produces tool-call facts, so the
        // capability follows the route the record actually took: a Responses
        // run that fell back to HTTP/SSE reports no tool-call metrics either.
        if record.transport.actual_route == Some(TransportRoute::Websocket) {
            caps |= Self::TOOL_CALLS;
        }
        // A fired planned abort is errored at the transport but is not an
        // error for accounting: the plan asked for the cancellation, so it is
        // excluded from the error counts and counted separately as a planned
        // abort. Withholding the capability is what excludes it, because every
        // per-record error-side write is gated on it -- `ErrorRequestCount`,
        // `ContextOverflowCount` and `ErrorInputSequenceLength` in
        // `ColumnStore::populate_raw_metrics`, and the `CompletedRequestCount`
        // and `RequestErrorRate` derived from them. The row keeps its `Failed`
        // outcome, so it stays outside latency and throughput, and the live
        // heartbeat projections exclude it too -- `live_record_counters` and
        // `live_record_timings` both drop a fired planned abort, so a run that
        // fires them reports the same outcome live as at terminal.
        if crate::model::metrics::outcome::Outcome::of_record(record).is_unsuccessful()
            && !record.planned_abort_fired()
        {
            caps |= Self::UNSUCCESSFUL;
        }
        // Run eligibility is a union across prepared profiles. The observer's
        // request-local fact narrows it for output-side usage so a token-producing
        // sibling cannot expose these metrics on an embedding-only record.
        if record.produces_tokens == Some(false) {
            caps.remove(Self::OUTPUT_TOKENS);
        }
        caps
    }
}

/// Who writes a metric's value.
///
/// Naming the producer is what keeps the derived loop correct: a metric written
/// from outside the accumulator must not also be derived, and an injected metric
/// whose producer is not declared here would be silently overwritten.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricSource {
    /// Written by the metrics accumulator itself, from records or from other
    /// metrics. The overwhelming majority.
    Computed,
    /// Supplied from outside the accumulator by the named producer. The derived
    /// loop must not trial to compute these.
    Injected(Producer),
}

/// The code that supplies an injected metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Producer {
    /// The GPU telemetry accumulator, through `attach_to` on the finalized
    /// summary (the results crate's GPU telemetry accumulator).
    GpuTelemetry,
    /// `MetricsAccumulator::apply_worker_group_network_rtt`: each worker group's
    /// RTT is stamped on its own records and adjusts them at summarize time.
    NetworkRtt,
    /// The sweep-line curve bundle, computed at summarize time from the
    /// in-flight concurrency and token curves rather than per record.
    SweepLine,
    /// The AgentX theoretical prefix-cache accumulator (`agentx/src/metrics.rs`).
    AgentX,
    /// The replay send-lag family, computed at summarize time from the raw
    /// `replay_send_schedule_offset` column rather than per record
    /// (`aiperf_results::metrics::accumulator`'s `inject_replay_sched_lag`).
    ReplaySchedLag,
    /// The E2E normalized-interactivity p75/p90 family, computed at summarize
    /// time from aligned request-latency and output-length columns.
    E2eNormalizedInteractivity,
    /// Nothing in this build. The row is retained because `MetricTagId`'s
    /// discriminants are a wire ordinal: deleting a catalog row re-points every
    /// tag after it with no error path.
    Retired,
}

impl MetricSource {
    /// Whether the accumulator's derived loop must skip this metric.
    #[inline]
    pub const fn is_injected(self) -> bool {
        matches!(self, Self::Injected(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::metrics::window::Phase;

    fn record(route: Option<TransportRoute>) -> RecordIngest {
        let mut record = RecordIngest::minimal(0, 1_000, Phase::Profiling);
        record.transport.actual_route = route;
        record
    }

    #[test]
    fn tool_calls_capability_follows_the_websocket_route() {
        let websocket = Capabilities::of_record(
            Capabilities::empty(),
            &record(Some(TransportRoute::Websocket)),
        );
        assert!(
            websocket.contains(Capabilities::TOOL_CALLS),
            "a WebSocket-delivered record can report tool-call facts"
        );

        for route in [None, Some(TransportRoute::HttpSse)] {
            let other = Capabilities::of_record(Capabilities::empty(), &record(route));
            assert!(
                !other.contains(Capabilities::TOOL_CALLS),
                "only the WebSocket route produces tool-call metrics, got {route:?}"
            );
        }
    }

    #[test]
    fn tool_calls_is_record_level_and_a_run_bit_cannot_forge_it() {
        // `TOOL_CALLS` is stripped from the run bits and re-derived per record,
        // so a run that merely *could* use WebSocket cannot claim the metric on
        // a record that was actually delivered over another route.
        let forged = Capabilities::of_record(Capabilities::all(), &record(None));
        assert!(!forged.contains(Capabilities::TOOL_CALLS));
        assert!(Capabilities::RECORD_LEVEL.contains(Capabilities::TOOL_CALLS));
    }

    #[test]
    fn output_usage_metrics_require_output_token_eligibility() {
        use crate::model::metrics::catalog::spec_for;
        use crate::model::report::metric_tag::MetricTagId;

        let output_usage = [
            MetricTagId::UsageCompletionTokens,
            MetricTagId::UsageTotalTokens,
            MetricTagId::UsageReasoningTokens,
            MetricTagId::UsageCompletionAudioTokens,
            MetricTagId::UsageAcceptedPredictionTokens,
            MetricTagId::UsageRejectedPredictionTokens,
            MetricTagId::TotalUsageCompletionTokens,
            MetricTagId::TotalUsageTotalTokens,
            MetricTagId::TotalUsageReasoningTokens,
            MetricTagId::TotalUsageCompletionAudioTokens,
            MetricTagId::TotalUsageAcceptedPredictionTokens,
            MetricTagId::TotalUsageRejectedPredictionTokens,
        ];
        for tag in output_usage {
            let applies = spec_for(tag).applies;
            assert!(
                applies.contains(Capabilities::USAGE),
                "{tag:?} must require a usage block"
            );
            assert!(
                applies.contains(Capabilities::OUTPUT_TOKENS),
                "{tag:?} must match the oracle's output-token-only filter"
            );
        }

        for tag in [
            MetricTagId::UsagePromptTokens,
            MetricTagId::TotalUsagePromptTokens,
        ] {
            assert!(
                !spec_for(tag).applies.contains(Capabilities::OUTPUT_TOKENS),
                "{tag:?} remains valid for input-only usage"
            );
        }
    }

    #[test]
    fn record_output_eligibility_narrows_the_mixed_run_union() {
        let mut embedding = record(None);
        embedding.produces_tokens = Some(false);
        embedding.usage.prompt_tokens = Some(7);
        embedding.usage.completion_tokens = Some(0);
        let embedding_caps = Capabilities::of_record(Capabilities::all(), &embedding);
        assert!(embedding_caps.contains(Capabilities::USAGE));
        assert!(!embedding_caps.contains(Capabilities::OUTPUT_TOKENS));

        let mut chat = record(None);
        chat.produces_tokens = Some(true);
        chat.usage.completion_tokens = Some(1);
        let chat_caps = Capabilities::of_record(Capabilities::all(), &chat);
        assert!(chat_caps.contains(Capabilities::USAGE));
        assert!(chat_caps.contains(Capabilities::OUTPUT_TOKENS));
    }
}
