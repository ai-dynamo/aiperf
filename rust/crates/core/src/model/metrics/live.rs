// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation-free projection of terminal records into live metric observations.

use crate::model::exchange::measure::ErrorDetails;

use crate::model::metrics::RecordIngest;
use crate::model::metrics::capabilities::Capabilities;
use crate::model::metrics::catalog::CATALOG;
use crate::model::metrics::outcome::Outcome;
use crate::model::report::metric_tag::MetricTagId;
use crate::model::report::units::Unit;

/// One record's benchmark admission and eligible return counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LiveRecordCounters {
    /// Benchmark admissions, including context-overflow skips but excluding
    /// prewarm, loop-scenario load requests and fired planned aborts.
    pub issued: u64,
    /// Successful eligible returns.
    pub completed: u64,
    /// Unsuccessful eligible returns, including empty responses.
    pub errored: u64,
}

/// Projects the shared record-based admission/return counter definition.
pub fn live_record_counters(record: &RecordIngest) -> LiveRecordCounters {
    // A loop scenario's load request writes no metric row, so it is no more a
    // terminal `RequestCount`/`ErrorRequestCount` member than a prewarm is.
    if record.is_prewarm || record.outside_slice {
        return LiveRecordCounters::default();
    }
    // A fired planned abort is `Failed` at the transport but is the plan's own
    // outcome: the terminal counters exclude it from both the error count and
    // the admission count, because `Capabilities::of_record` withholds
    // `UNSUCCESSFUL` so it writes neither `RequestCount` nor
    // `ErrorRequestCount`. The live heartbeat counters must agree, or a run
    // that fires planned aborts reports a different outcome live than at
    // terminal.
    if record.planned_abort_fired() {
        return LiveRecordCounters::default();
    }
    let mut counters = LiveRecordCounters {
        issued: 1,
        ..Default::default()
    };
    if !record.context_overflow_skip {
        if Outcome::of_record(record).is_success() {
            counters.completed = 1;
        } else {
            counters.errored = 1;
        }
    }
    counters
}

/// One eligible record's outcome and live timing samples, in milliseconds.
#[derive(Debug, Clone, Copy)]
pub struct LiveRecordTimings {
    /// Successful or unsuccessful benchmark return, excluding skipped records.
    pub outcome: Outcome,
    /// Streaming, token-producing first-token latency when observed.
    pub ttft_ms: Option<f64>,
    /// One bundled-chunk-aware ITL sample when its inputs exist.
    pub itl_ms: Option<f64>,
    /// Successful content-bounded request latency when observed.
    pub latency_ms: Option<f64>,
}

/// Whether a record contributes a benchmark return to live projections.
///
/// Prewarm, loop-scenario load requests, context-overflow skips and fired
/// planned aborts are excluded from both timing and histogram observations. Planned-abort intent alone does not
/// exclude a record: its cancellation must actually have fired.
fn is_live_benchmark_return(record: &RecordIngest) -> bool {
    !record.is_prewarm
        && !record.outside_slice
        && !record.context_overflow_skip
        && !record.planned_abort_fired()
}

/// Projects the common local/distributed live eligibility and timing contract.
/// Prewarm, context-overflow skips and fired planned aborts are not benchmark
/// returns. Unsuccessful returns contribute only their outcome; streaming token
/// capabilities gate TTFT/ITL.
pub fn live_record_timings(
    run_capabilities: Capabilities,
    record: &RecordIngest,
) -> Option<LiveRecordTimings> {
    if !is_live_benchmark_return(record) {
        return None;
    }
    let outcome = Outcome::of_record(record);
    let mut timings = LiveRecordTimings {
        outcome,
        ttft_ms: None,
        itl_ms: None,
        latency_ms: None,
    };
    if outcome.is_success() {
        let caps = Capabilities::of_record(run_capabilities, record);
        let streaming = caps.contains(
            crate::model::metrics::catalog::spec_for(MetricTagId::TimeToFirstToken).applies,
        );
        timings.ttft_ms = streaming
            .then_some(record.first_token_ns)
            .flatten()
            .and_then(|first| first.checked_sub(record.start_ns))
            .filter(|delta| *delta >= 0)
            .map(|delta| delta as f64 / 1e6);
        timings.latency_ms =
            (record.end_ns >= record.start_ns).then(|| record.latency_ns() as f64 / 1e6);
        if caps.contains(
            crate::model::metrics::catalog::spec_for(MetricTagId::InterTokenLatency).applies,
        ) {
            timings.itl_ms = timings
                .ttft_ms
                .zip(timings.latency_ms)
                .and_then(|(ttft, latency)| {
                    record
                        .tokens
                        .output_sequence_length()
                        .and_then(|osl| {
                            if record.tokens.first_content_chunk_explicit_empty {
                                crate::model::metrics::decode_tokens_after_explicit_empty_first_chunk(osl)
                            } else {
                                crate::model::metrics::decode_tokens_after_first_chunk(
                                    osl,
                                    record.tokens.first_content_chunk_tokens,
                                )
                            }
                        })
                        .map(|tokens| (latency - ttft) / tokens as f64)
                });
        }
    }
    Some(timings)
}

/// Frozen histogram boundaries for `aiperf.*` fallback metric families.
///
/// Matches the Python AIPerf implementation's default boundary set, applied to
/// every fallback histogram whose value is not in nanoseconds; the nanosecond
/// fallback family uses
/// `NANOSECOND_FALLBACK_BOUNDARIES`, and the four GenAI-semconv-mapped
/// histograms keep their own separate boundaries defined in the OTLP writer.
pub const FALLBACK_BOUNDARIES: &[f64] = &[
    0.0, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 250.0, 500.0, 750.0, 1000.0, 2500.0, 5000.0, 7500.0,
    10000.0,
];

/// Frozen fallback histogram boundaries expressed in raw nanoseconds.
pub const NANOSECOND_FALLBACK_BOUNDARIES: &[f64] = &[
    0.0,
    5_000_000.0,
    10_000_000.0,
    25_000_000.0,
    50_000_000.0,
    75_000_000.0,
    100_000_000.0,
    250_000_000.0,
    500_000_000.0,
    750_000_000.0,
    1_000_000_000.0,
    2_500_000_000.0,
    5_000_000_000.0,
    7_500_000_000.0,
    10_000_000_000.0,
];

/// One OTLP-mapped metric family produced from a terminal record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LiveMetric {
    /// `gen_ai.client.operation.duration` in seconds.
    Duration,
    /// `gen_ai.client.operation.time_to_first_chunk` in seconds.
    TimeToFirstChunk,
    /// `gen_ai.client.operation.time_per_output_chunk` in seconds.
    TimePerOutputChunk,
    /// `gen_ai.client.token.usage` in tokens.
    TokenUsage(LiveTokenType),
    /// A native `aiperf.*` fallback histogram for a per-record metric not covered
    /// by the four GenAI-semconv-mapped variants above.
    ///
    /// The histogram name is `aiperf.<native_name>`, unless `native_name` already
    /// starts with `"aiperf."` in which case it is used verbatim. Use
    /// [`fallback_histogram_name`] to compute the final OTLP name.
    Fallback {
        /// Stable catalog tag string (or user-registered name) for the metric.
        native_name: &'static str,
        /// OTLP/UCUM unit string for the histogram family.
        otel_unit: &'static str,
    },
}

/// The token direction attached to [`LiveMetric::TokenUsage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LiveTokenType {
    /// Input tokens sent to the model.
    Input,
    /// Output tokens produced by the model.
    Output,
}

/// One finite metric observation projected from a terminal record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveObservation {
    /// Metric family receiving the value.
    pub metric: LiveMetric,
    /// Observation value in the metric family's native unit.
    pub value: f64,
    /// OTLP `error.type` attribute.
    ///
    /// Populated on duration observations for errored or cancelled records only.
    /// Always `None` on token-usage observations — error attributes belong only on
    /// duration metrics, not token usage or resource attributes.
    pub error_type: Option<&'static str>,
    /// Explicit histogram boundaries.
    ///
    /// Present only on [`LiveMetric::Fallback`] observations; the four
    /// GenAI-semconv-mapped histogram families define their own boundaries
    /// separately in the OTLP writer.
    pub boundaries: Option<&'static [f64]>,
}

impl LiveObservation {
    /// Construct an operation-duration observation.
    pub const fn duration(value: f64) -> Self {
        Self {
            metric: LiveMetric::Duration,
            value,
            error_type: None,
            boundaries: None,
        }
    }

    /// Construct a time-to-first-chunk observation.
    pub const fn time_to_first_chunk(value: f64) -> Self {
        Self {
            metric: LiveMetric::TimeToFirstChunk,
            value,
            error_type: None,
            boundaries: None,
        }
    }

    /// Construct a time-per-output-chunk observation.
    pub const fn time_per_output_chunk(value: f64) -> Self {
        Self {
            metric: LiveMetric::TimePerOutputChunk,
            value,
            error_type: None,
            boundaries: None,
        }
    }

    /// Construct an input-token observation.
    pub const fn input_tokens(value: f64) -> Self {
        Self {
            metric: LiveMetric::TokenUsage(LiveTokenType::Input),
            value,
            error_type: None,
            boundaries: None,
        }
    }

    /// Construct an output-token observation.
    pub const fn output_tokens(value: f64) -> Self {
        Self {
            metric: LiveMetric::TokenUsage(LiveTokenType::Output),
            value,
            error_type: None,
            boundaries: None,
        }
    }

    /// Attach an `error.type` classification to this observation.
    pub const fn with_error_type(mut self, error_type: Option<&'static str>) -> Self {
        self.error_type = error_type;
        self
    }
}

/// Returns the OTLP histogram name for a fallback `aiperf.*` metric.
///
/// Prefixes `native_name` with `"aiperf."` unless the name already starts with
/// that prefix (e.g. `"aiperf.custom_metric"` passes through unchanged).
pub fn fallback_histogram_name(native_name: &str) -> String {
    if native_name.starts_with("aiperf.") {
        native_name.to_owned()
    } else {
        format!("aiperf.{native_name}")
    }
}

/// Returns the OTLP/UCUM unit string for a metric tag.
///
/// For built-in catalog tags, looks up the native unit and maps it via
/// [`Unit::otel_unit`](crate::model::report::units::Unit::otel_unit). For dynamically
/// registered tags that fall outside the static catalog, applies the
/// name-based fallback: `"ns"` for names ending in `_ns`, `"1"` otherwise.
fn fallback_otel_unit(tag: MetricTagId) -> &'static str {
    if tag.index() < CATALOG.len() {
        CATALOG[tag.index()].unit().otel_unit()
    } else if tag.as_str().ends_with("_ns") {
        "ns"
    } else {
        "1"
    }
}

/// Returns true when `tag` is already projected by one of the four
/// GenAI-semconv-mapped histogram families in [`project_record`].
///
/// Observations for these tags would duplicate what the mapped variants
/// already emit; fallback projection skips them.
fn is_genai_mapped(tag: MetricTagId) -> bool {
    tag == MetricTagId::RequestLatency
        || tag == MetricTagId::TimeToFirstToken
        || tag == MetricTagId::InterTokenLatency
        || tag == MetricTagId::InputSequenceLength
        || tag == MetricTagId::OutputSequenceLength
}

/// Returns whether `haystack` contains the ASCII `needle`, ignoring ASCII case
/// without allocating a normalized copy.
fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let needle = needle.as_bytes();
    needle.is_empty()
        || haystack
            .as_bytes()
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
}

/// Classify an error or cancellation into an OTLP `error.type` value.
///
/// Returns `None` for successful records. A contentless completion is an
/// error for metric eligibility even if the transport did not mark it failed.
///
/// First-match ordering (ported from the Python AIPerf implementation):
/// 1. Exact exported type name from [`ErrorDetails::report_type`].
/// 2. HTTP 5xx or 4xx status code from [`ErrorDetails::code`].
/// 3. Each cause in [`ErrorDetails::cause_chain`], in order, with timeout before
///    cancellation within each cause.
/// 4. A message containing both `json` and either `parse` or `decode`,
///    case-insensitively.
/// 5. Fallback: `"_OTHER"`.
fn classify_error_type(
    is_error: bool,
    canceled: bool,
    details: Option<&ErrorDetails>,
) -> Option<&'static str> {
    if !is_error && !canceled {
        return None;
    }
    let Some(d) = details else {
        // No typed details available.
        return if canceled {
            Some("cancelled")
        } else {
            Some("_OTHER")
        };
    };
    // The exported type is not always derivable from the native kind: classified
    // transport failures and endpoint-supplied labels can override it.
    match d.report_type() {
        "timeout" | "asyncio.TimeoutError" | "TimeoutError" => return Some("timeout"),
        "cancelled" | "RequestCancellationError" => return Some("cancelled"),
        _ => {}
    }
    // Status classification applies to every kind, but only after the exported
    // type so synthetic cancellation and timeout statuses retain their meaning.
    if let Some(code) = d.code {
        if (500..=599).contains(&code) {
            return Some("http_5xx");
        }
        if (400..=499).contains(&code) {
            return Some("http_4xx");
        }
    }
    for cause in d.cause_chain.iter().flatten() {
        if contains_ascii_case_insensitive(cause, "timeout") {
            return Some("timeout");
        }
        if contains_ascii_case_insensitive(cause, "cancel") {
            return Some("cancelled");
        }
    }
    if contains_ascii_case_insensitive(&d.message, "json")
        && (contains_ascii_case_insensitive(&d.message, "parse")
            || contains_ascii_case_insensitive(&d.message, "decode"))
    {
        return Some("parse_error");
    }
    Some("_OTHER")
}

/// Project all eligible live observations from `record` without cloning its token arrivals.
pub fn project_record(record: &RecordIngest, mut emit: impl FnMut(LiveObservation)) {
    if !is_live_benchmark_return(record) {
        return;
    }

    let outcome = crate::model::metrics::outcome::Outcome::of_record(record);
    let error_type = classify_error_type(
        record.errored || outcome == crate::model::metrics::outcome::Outcome::Empty,
        record.canceled,
        record.error_details.as_ref(),
    );

    if record.end_ns >= record.start_ns {
        emit(
            LiveObservation::duration(record.latency_ns() as f64 / 1_000_000_000.0)
                .with_error_type(error_type),
        );
    }
    if let Some(first_token_ns) = record.first_token_ns
        && first_token_ns >= record.start_ns
    {
        emit(
            LiveObservation::time_to_first_chunk(
                (first_token_ns - record.start_ns) as f64 / 1_000_000_000.0,
            )
            .with_error_type(error_type),
        );
    }
    // GenAI time-per-output-chunk maps to one per-record ITL scalar, not
    // the ICL gap series. Subtract the first chunk's token bundle from OSL.
    if let Some(first_token_ns) = record.first_token_ns
        && first_token_ns >= record.start_ns
        && let Some(decode_tokens) = record.tokens.output_sequence_length().and_then(|osl| {
            if record.tokens.first_content_chunk_explicit_empty {
                crate::model::metrics::decode_tokens_after_explicit_empty_first_chunk(osl)
            } else {
                crate::model::metrics::decode_tokens_after_first_chunk(
                    osl,
                    record.tokens.first_content_chunk_tokens,
                )
            }
        })
    {
        let decode_ns = record.latency_ns() - (first_token_ns - record.start_ns);
        emit(
            LiveObservation::time_per_output_chunk(
                decode_ns as f64 / decode_tokens as f64 / 1_000_000_000.0,
            )
            .with_error_type(error_type),
        );
    }
    // Token-usage observations are emitted only when counts are present; error attributes are
    // not attached to token-usage metrics.
    if outcome.is_success() {
        if let Some(input_tokens) = record.tokens.input {
            emit(LiveObservation::input_tokens(input_tokens as f64));
        }
        if let Some(output_tokens) = record.tokens.output
            && output_tokens > 0
        {
            emit(LiveObservation::output_tokens(output_tokens as f64));
        }
    }

    if record.turn_index == 0
        && let Some(drop_ns) = record.credit_drop_ns
        && record.start_ns >= drop_ns
    {
        emit(LiveObservation {
            metric: LiveMetric::Fallback {
                native_name: "credit_drop_latency",
                otel_unit: "ns",
            },
            value: (record.start_ns - drop_ns) as f64,
            error_type: None,
            boundaries: Some(FALLBACK_BOUNDARIES),
        });
    }

    // Generated record metrics use the same successful-only eligibility as the store.
    if outcome.is_success() {
        // Time to first non-reasoning output token (distinct from TTFT for reasoning models).
        if let Some(first_output_token_ns) = record.first_output_token_ns
            && first_output_token_ns >= record.start_ns
        {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "time_to_first_output_token",
                    otel_unit: "ns",
                },
                value: (first_output_token_ns - record.start_ns) as f64,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }

        // Reasoning and tool token counts follow the same successful-only contract as token-usage:
        // errored/cancelled records have unreliable counts.
        if let Some(reasoning) = record.tokens.reasoning {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "reasoning_token_count",
                    otel_unit: "{token}",
                },
                value: reasoning as f64,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }
        if let Some(payload_tokens) = record.tool_payload_tokens {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "tool_payload_tokens",
                    otel_unit: "{token}",
                },
                value: payload_tokens as f64,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }

        // Tool call count is structural for successful records.
        if let Some(tool_calls) = record.tool_call_count {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "tool_call_count",
                    otel_unit: "1",
                },
                value: tool_calls as f64,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }

        // Audio / image / video endpoint metrics.
        if let Some(audio_s) = record.audio_duration_s
            && audio_s > 0.0
            && audio_s.is_finite()
        {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "audio_duration",
                    otel_unit: "s",
                },
                value: audio_s,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }
        if let Some(images) = record.num_images
            && images > 0
        {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "num_images",
                    otel_unit: "{image}",
                },
                value: images as f64,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }
        if let Some(video_s) = record.video_inference_seconds
            && video_s.is_finite()
        {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "video_inference_time",
                    otel_unit: "s",
                },
                value: video_s,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }
        if let Some(video_mb) = record.video_peak_memory_mb
            && video_mb.is_finite()
        {
            emit(LiveObservation {
                metric: LiveMetric::Fallback {
                    native_name: "video_peak_memory",
                    // The server reports `peak_memory_mb` in MiB, and the catalog
                    // declares `VideoPeakMemory` as `Unit::Megabyte` (2^20 bytes).
                    // Derive the wire unit from that unit rather than restating a
                    // literal, so the binary/decimal prefix cannot drift apart.
                    otel_unit: Unit::Megabyte.otel_unit(),
                },
                value: video_mb,
                error_type: None,
                boundaries: Some(FALLBACK_BOUNDARIES),
            });
        }

        // HTTP trace timing (nanoseconds) and data sizes — emitted only when the HTTP trace
        // is populated (transport-level HTTP tracing must be enabled).
        let http = &record.http;
        for (name, ns) in [
            ("stream_setup_latency", http.stream_setup_ns),
            ("http_req_blocked", http.blocked_ns),
            ("http_req_dns_lookup", http.dns_lookup_ns),
            ("http_req_connecting", http.connecting_ns),
            ("http_req_sending", http.sending_ns),
            ("http_req_waiting", http.waiting_ns),
            ("http_req_receiving", http.receiving_ns),
            ("http_req_duration", http.duration_ns),
        ] {
            if let Some(v) = ns
                && v >= 0
            {
                emit(LiveObservation {
                    metric: LiveMetric::Fallback {
                        native_name: name,
                        otel_unit: "ns",
                    },
                    value: v as f64,
                    error_type: None,
                    boundaries: Some(FALLBACK_BOUNDARIES),
                });
            }
        }
        for (name, bytes) in [
            ("http_req_data_sent", http.data_sent_bytes),
            ("http_req_data_received", http.data_received_bytes),
        ] {
            if let Some(v) = bytes {
                emit(LiveObservation {
                    metric: LiveMetric::Fallback {
                        native_name: name,
                        otel_unit: "By",
                    },
                    value: v as f64,
                    error_type: None,
                    boundaries: Some(FALLBACK_BOUNDARIES),
                });
            }
        }
        for (name, count) in [
            ("http_req_chunks_sent", http.chunks_sent),
            ("http_req_chunks_received", http.chunks_received),
        ] {
            if let Some(v) = count {
                emit(LiveObservation {
                    metric: LiveMetric::Fallback {
                        native_name: name,
                        otel_unit: "1",
                    },
                    value: v as f64,
                    error_type: None,
                    boundaries: Some(FALLBACK_BOUNDARIES),
                });
            }
        }
    }

    // Fallback `aiperf.*` histograms for per-record metric overrides not already
    // covered by the four GenAI-semconv-mapped variants above.
    // Booleans (MetricValue::Absent) and non-finite values are skipped by
    // `MetricValue::as_f64()` returning None.
    for &(tag, value) in &record.metric_overrides {
        if is_genai_mapped(tag) {
            continue;
        }
        let Some(numeric_value) = value.as_f64() else {
            continue;
        };
        let otel_unit = fallback_otel_unit(tag);
        emit(LiveObservation {
            metric: LiveMetric::Fallback {
                native_name: tag.as_str(),
                otel_unit,
            },
            value: numeric_value,
            error_type: None,
            boundaries: Some(FALLBACK_BOUNDARIES),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::measure::ErrorDetails;
    use crate::model::exchange::measure::ErrorKind;

    use crate::model::metrics::RecordIngest;
    use crate::model::metrics::value::MetricValue;
    use crate::model::metrics::window::Phase;
    use crate::model::report::metric_tag::MetricTagId;

    #[test]
    fn live_record_timings_and_counters_cover_the_complete_eligibility_contract() {
        let mut record = RecordIngest::minimal(0, 140_000_000, Phase::Profiling);
        record.set_token_arrivals(&[20_000_000, 100_000_000]);
        record.last_content_ns = Some(100_000_000);
        record.tokens.output = Some(10);
        record.tokens.first_content_chunk_tokens = Some(4);
        record.usage.completion_tokens = Some(99);
        let caps = Capabilities::all();
        let timings = live_record_timings(caps, &record).unwrap();
        assert_eq!(timings.outcome, Outcome::Complete);
        assert_eq!(timings.ttft_ms, Some(20.0));
        assert_eq!(timings.latency_ms, Some(100.0));
        assert!((timings.itl_ms.unwrap() - 80.0 / 6.0).abs() < 1e-12);
        assert_eq!(
            live_record_counters(&record),
            LiveRecordCounters {
                issued: 1,
                completed: 1,
                errored: 0
            }
        );
        for missing in [Capabilities::STREAMING, Capabilities::OUTPUT_TOKENS] {
            let timings = live_record_timings(caps.difference(missing), &record).unwrap();
            assert_eq!(
                (timings.ttft_ms, timings.itl_ms, timings.latency_ms),
                (None, None, Some(100.0))
            );
        }
        for osl in [0, 1] {
            let mut short = record.clone();
            short.tokens.output = Some(osl);
            assert_eq!(live_record_timings(caps, &short).unwrap().itl_ms, None);
        }
        let mut no_tokens = record.clone();
        no_tokens.first_token_ns = None;
        no_tokens.token_frame_count = 0;
        no_tokens.tokens.output = None;
        let timings = live_record_timings(caps, &no_tokens).unwrap();
        assert_eq!(
            (timings.ttft_ms, timings.itl_ms, timings.latency_ms),
            (None, None, Some(100.0))
        );
        let mut empty = no_tokens.clone();
        empty.last_content_ns = None;
        let timings = live_record_timings(caps, &empty).unwrap();
        assert_eq!(timings.outcome, Outcome::Empty);
        assert_eq!(
            (timings.ttft_ms, timings.itl_ms, timings.latency_ms),
            (None, None, None)
        );
        assert_eq!(
            live_record_counters(&empty),
            LiveRecordCounters {
                issued: 1,
                completed: 0,
                errored: 1
            }
        );
        let mut prewarm = record.clone();
        prewarm.is_prewarm = true;
        assert!(live_record_timings(caps, &prewarm).is_none());
        assert_eq!(
            live_record_counters(&prewarm),
            LiveRecordCounters::default()
        );
        record.context_overflow_skip = true;
        assert!(live_record_timings(caps, &record).is_none());
        assert_eq!(
            live_record_counters(&record),
            LiveRecordCounters {
                issued: 1,
                completed: 0,
                errored: 0
            }
        );
    }

    fn collect(record: &RecordIngest) -> Vec<LiveObservation> {
        let mut out = Vec::new();
        project_record(record, |obs| out.push(obs));
        out
    }

    fn classify_details(details: &ErrorDetails) -> Option<&'static str> {
        classify_error_type(true, false, Some(details))
    }

    fn error_with_causes(causes: &[&str]) -> ErrorDetails {
        let mut details = ErrorDetails::other("request failed");
        details.cause_chain = Some(causes.iter().map(|cause| (*cause).to_owned()).collect());
        details
    }

    /// `video_peak_memory` carries a MiB value (the endpoint's `peak_memory_mb`),
    /// so its OTLP unit must be the UCUM *binary* mebibyte code `MiBy`, not the
    /// decimal `MBy` (10^6 bytes), which would understate the value by 4.63%
    /// (1 - 10^6/2^20).
    #[test]
    fn video_peak_memory_is_labelled_with_the_binary_mebibyte_unit() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        // Generated endpoint fallbacks are success-only: a record with no content
        // classifies as `Outcome::Empty` and projects none of them.
        record.last_content_ns = Some(2_000_000_000);
        record.tokens.output = Some(1);
        record.video_peak_memory_mb = Some(1024.0);

        let observation = collect(&record)
            .into_iter()
            .find(|observation| {
                matches!(
                    observation.metric,
                    LiveMetric::Fallback {
                        native_name: "video_peak_memory",
                        ..
                    }
                )
            })
            .expect("video_peak_memory must be projected");

        let LiveMetric::Fallback { otel_unit, .. } = observation.metric else {
            panic!("filtered on LiveMetric::Fallback")
        };
        assert_eq!(otel_unit, "MiBy");
        assert_eq!(otel_unit, Unit::Megabyte.otel_unit());
        assert_eq!(observation.value, 1024.0, "the MiB value is not rescaled");
    }

    #[test]
    fn otel_duration_ends_at_content_before_usage_and_done() {
        let mut record = RecordIngest::minimal(0, 105_400_000, Phase::Profiling);
        record.set_token_arrivals(&[20_000_000, 100_000_000]);
        record.last_content_ns = Some(100_000_000);
        let durations: Vec<_> = collect(&record)
            .into_iter()
            .filter(|observation| observation.metric == LiveMetric::Duration)
            .collect();
        assert_eq!(durations, vec![LiveObservation::duration(0.1)]);
    }

    #[test]
    fn otel_time_per_output_chunk_is_one_itl_scalar_not_the_icl_series() {
        let mut record = RecordIngest::minimal(0, 105_400_000, Phase::Profiling);
        let arrivals: Vec<_> = (0..10)
            .map(|index| 20_000_000 + index * 80_000_000 / 9)
            .collect();
        record.set_token_arrivals(&arrivals);
        record.last_content_ns = Some(100_000_000);
        record.tokens.output = Some(10);
        let observations = collect(&record);
        let itl: Vec<_> = observations
            .iter()
            .filter(|observation| observation.metric == LiveMetric::TimePerOutputChunk)
            .collect();
        assert_eq!(
            itl.len(),
            1,
            "one ITL observation per request, not nine ICL gaps"
        );
        assert!((itl[0].value - 0.08 / 9.0).abs() < 1e-12);
        record.tokens.first_content_chunk_tokens = Some(3);
        let bundled = collect(&record);
        let itl = bundled
            .iter()
            .find(|observation| observation.metric == LiveMetric::TimePerOutputChunk)
            .unwrap();
        assert!((itl.value - 0.08 / 7.0).abs() < 1e-12);
    }

    #[test]
    fn otel_maps_itl_override_without_suppressing_icl_fallback() {
        assert!(is_genai_mapped(MetricTagId::InterTokenLatency));
        assert!(!is_genai_mapped(MetricTagId::InterChunkLatency));
    }

    /// Verify a successful record still emits a duration observation with no error_type.
    #[test]
    fn successful_record_emits_duration_with_no_error_type() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.last_content_ns = Some(2_000_000_000);
        let obs = collect(&record);
        assert!(!obs.is_empty());
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be present for a successful record");
        assert_eq!(dur.error_type, None);
        assert_eq!(dur.boundaries, None);
    }

    #[test]
    fn empty_completion_labels_duration_without_token_usage() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.tokens.input = Some(8);
        assert_eq!(
            crate::model::metrics::outcome::Outcome::of_record(&record),
            crate::model::metrics::outcome::Outcome::Empty
        );
        let observations = collect(&record);
        let duration = observations
            .iter()
            .find(|observation| observation.metric == LiveMetric::Duration)
            .expect("empty completion still has a duration");
        assert_eq!(duration.error_type, Some("_OTHER"));
        assert!(
            observations
                .iter()
                .all(|observation| { !matches!(observation.metric, LiveMetric::TokenUsage(_)) })
        );
    }

    /// An errored record with an HTTP 5xx status emits a duration observation whose
    /// `error_type` is `"http_5xx"`.
    #[test]
    fn errored_record_projects_duration_observations_with_error_type() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails {
            kind: ErrorKind::Http,
            code: Some(503),
            message: "service unavailable".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration observation must be emitted for an errored record");
        assert_eq!(dur.error_type, Some("http_5xx"));
    }

    #[test]
    fn report_type_mapping_precedes_http_and_unmapped_types_fall_through() {
        for (report_type, expected) in [
            ("timeout", "timeout"),
            ("asyncio.TimeoutError", "timeout"),
            ("TimeoutError", "timeout"),
            ("cancelled", "cancelled"),
            ("RequestCancellationError", "cancelled"),
        ] {
            for code in [None, Some(503)] {
                let mut details = ErrorDetails::http(503, "synthetic status");
                details.code = code;
                details.report_type_override = Some(
                    crate::model::exchange::measure::ReportTypeOverride::Endpoint(
                        report_type.to_owned(),
                    ),
                );
                assert_eq!(
                    classify_details(&details),
                    Some(expected),
                    "report_type={report_type}, code={code:?}"
                );
            }
        }

        for (code, expected) in [
            (None, "_OTHER"),
            (Some(499), "http_4xx"),
            (Some(503), "http_5xx"),
        ] {
            let mut details = ErrorDetails::http(499, "unmapped type");
            details.code = code;
            details.report_type_override = Some(
                crate::model::exchange::measure::ReportTypeOverride::Endpoint(
                    "ClientConnectorError".to_owned(),
                ),
            );
            assert_eq!(classify_details(&details), Some(expected));
        }
    }

    #[test]
    fn direct_cancellation_timeout_and_plain_http_statuses_match_oracle() {
        assert_eq!(
            classify_details(&ErrorDetails::cancelled("client closed request")),
            Some("cancelled")
        );

        let timeout = ErrorDetails {
            kind: ErrorKind::Timeout,
            code: Some(504),
            message: "video poll deadline exceeded".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        };
        assert_eq!(classify_details(&timeout), Some("timeout"));

        assert_eq!(
            classify_details(&ErrorDetails::http(499, "server returned 499")),
            Some("http_4xx")
        );
    }

    #[test]
    fn http_status_precedes_cause_chain_and_message_rules() {
        for (code, expected) in [(503, "http_5xx"), (429, "http_4xx")] {
            let mut details = error_with_causes(&["TimeoutError", "CancelledError"]);
            details.code = Some(code);
            details.message = "JSON parse failed".to_owned();
            assert_eq!(classify_details(&details), Some(expected));
        }
    }

    #[test]
    fn cause_chain_preserves_cause_order_and_timeout_precedence_within_a_cause() {
        for (causes, expected) in [
            (&["ReQuEsT CaNcElLeD", "TimeoutError"][..], "cancelled"),
            (&["TiMeOuTError", "RequestCancellationError"][..], "timeout"),
            (&["unmatched", "CaNcElLeD"][..], "cancelled"),
            (&["CancelledAfterTimeout"][..], "timeout"),
        ] {
            assert_eq!(classify_details(&error_with_causes(causes)), Some(expected));
        }
    }

    /// The canonical `TimeoutError` report type maps to `"timeout"`.
    #[test]
    fn timeout_report_type_classifies_as_timeout() {
        let mut record = RecordIngest::minimal(1_000_000_000, 3_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails {
            kind: ErrorKind::Timeout,
            code: None,
            message: "read timeout".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("timeout"));
    }

    /// The oracle's `RequestSendTimeout` (code 0, no cause chain) is not in its
    /// `_ERROR_TYPE_MAP`, so it falls through to `"_OTHER"` rather than `"timeout"`.
    #[test]
    fn send_timeout_classifies_as_other_like_the_oracle() {
        let mut record = RecordIngest::minimal(1_000_000_000, 3_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails::send_timeout());
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("_OTHER"));
    }

    /// Typed content failures are not wire decode failures in GenAI semconv.
    #[test]
    fn native_content_failures_keep_other_semconv_classification() {
        for error in [
            ErrorDetails::content_parse_miss(),
            ErrorDetails::invalid_inference_result(0),
            ErrorDetails::invalid_inference_result(1),
        ] {
            let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
            record.errored = true;
            record.error_details = Some(error);
            let obs = collect(&record);
            let duration = obs
                .iter()
                .find(|o| o.metric == LiveMetric::Duration)
                .unwrap();
            assert_eq!(duration.error_type, Some("_OTHER"));
        }
    }

    #[test]
    fn decode_error_kind_classifies_as_parse_error() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails {
            kind: ErrorKind::Decode,
            code: None,
            message: "failed to parse JSON body".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("parse_error"));
    }

    #[test]
    fn json_message_rule_is_kind_independent_and_requires_parse_or_decode() {
        for (kind, message, expected) in [
            (
                ErrorKind::Other,
                "JSON parse error at line 5",
                "parse_error",
            ),
            (
                ErrorKind::Other,
                "Failed to json decode response",
                "parse_error",
            ),
            (ErrorKind::Decode, "unrelated response failure", "_OTHER"),
            (ErrorKind::Other, "json response", "_OTHER"),
            (ErrorKind::Other, "parse failure", "_OTHER"),
        ] {
            let details = ErrorDetails {
                kind,
                code: None,
                message: message.to_owned(),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            };
            assert_eq!(
                classify_details(&details),
                Some(expected),
                "kind={kind:?}, message={message:?}"
            );
        }
    }

    /// An error kind with no mapped type, cause, or JSON parse/decode message
    /// falls back to `"_OTHER"`.
    #[test]
    fn unclassified_error_falls_back_to_other() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails {
            kind: ErrorKind::Connect,
            code: None,
            message: "connection refused".into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("_OTHER"));
    }

    /// An errored record with no token counts must not emit any `TokenUsage` observation;
    /// fabricating zero tokens would corrupt aggregate stats.
    #[test]
    fn token_usage_not_emitted_for_errored_record_with_no_token_counts() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails::http(500, "internal server error"));
        // tokens.input and tokens.output are both None (default from minimal)
        let obs = collect(&record);
        let has_token_usage = obs
            .iter()
            .any(|o| matches!(o.metric, LiveMetric::TokenUsage(_)));
        assert!(
            !has_token_usage,
            "no token-usage observation for errored record with no counts"
        );
    }

    #[test]
    fn histogram_projection_shares_benchmark_return_eligibility() {
        use crate::model::metrics::ingest::AgentRecordFields;

        let mut eligible = RecordIngest::minimal(100_000_000, 700_000_000, Phase::Profiling);
        eligible.first_token_ns = Some(200_000_000);
        eligible.set_token_arrivals(&[200_000_000, 250_000_000, 350_000_000]);
        eligible.tokens.input = Some(5);
        eligible.tokens.output = Some(7);
        let expected = vec![
            LiveObservation::duration(0.6),
            LiveObservation::time_to_first_chunk(0.1),
            LiveObservation::time_per_output_chunk(0.5 / 6.0),
            LiveObservation::input_tokens(5.0),
            LiveObservation::output_tokens(7.0),
        ];
        assert!(live_record_timings(Capabilities::all(), &eligible).is_some());
        assert_eq!(collect(&eligible), expected);

        let mut prewarm = eligible.clone();
        prewarm.is_prewarm = true;
        let mut context_overflow = eligible.clone();
        context_overflow.errored = true;
        context_overflow.context_overflow_skip = true;
        let mut fired_planned_abort = eligible.clone();
        fired_planned_abort.errored = true;
        fired_planned_abort.cancellation_observed_ns = Some(400_000_000);
        fired_planned_abort.agent = Some(Box::new(AgentRecordFields {
            compaction_expected_effect: Some("no_mutation_aborted".into()),
            ..AgentRecordFields::default()
        }));
        assert!(fired_planned_abort.planned_abort_fired());
        let mut outside_slice = eligible.clone();
        outside_slice.outside_slice = true;

        for excluded in [
            prewarm,
            context_overflow,
            fired_planned_abort,
            outside_slice.clone(),
        ] {
            assert!(live_record_timings(Capabilities::all(), &excluded).is_none());
            assert!(collect(&excluded).is_empty());
        }
        // Like a prewarm, a loop load request is no terminal-counter member.
        assert_eq!(
            live_record_counters(&outside_slice),
            LiveRecordCounters::default()
        );

        let mut unfired_planned_abort = eligible;
        unfired_planned_abort.agent = Some(Box::new(AgentRecordFields {
            compaction_expected_effect: Some("no_mutation_aborted".into()),
            ..AgentRecordFields::default()
        }));
        assert!(!unfired_planned_abort.planned_abort_fired());
        assert_eq!(collect(&unfired_planned_abort), expected);
    }

    /// An HTTP 4xx response maps to `"http_4xx"`.
    #[test]
    fn http_4xx_classifies_correctly() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails::http(429, "too many requests"));
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("http_4xx"));
    }

    /// A cancelled record with no typed details classifies as `"cancelled"`.
    #[test]
    fn cancelled_record_with_no_details_classifies_as_cancelled() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.canceled = true;
        // No error_details.
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("cancelled"));
    }

    /// An SSE error (`kind=Sse, code=Some(502)`) must classify as `"http_5xx"` — the
    /// status-code check is unconditional (not gated to `kind==Http`), so non-Http kinds
    /// with a 5xx code still reach `"http_5xx"` at step 1.
    #[test]
    fn sse_error_with_5xx_code_classifies_as_http_5xx() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails::sse("upstream error"));
        let obs = collect(&record);
        let dur = obs
            .iter()
            .find(|o| o.metric == LiveMetric::Duration)
            .expect("duration must be emitted");
        assert_eq!(dur.error_type, Some("http_5xx"));
    }

    /// Token-usage observations are suppressed for errored records even when actual token
    /// counts are present — errored records produce unreliable counts that would corrupt
    /// aggregate stats, so the successful-outcome guard is unconditional.
    #[test]
    fn token_usage_suppressed_for_errored_record_with_real_counts() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.error_details = Some(ErrorDetails::http(500, "internal server error"));
        record.tokens.input = Some(128);
        record.tokens.output = Some(64);
        let obs = collect(&record);
        let has_token_usage = obs
            .iter()
            .any(|o| matches!(o.metric, LiveMetric::TokenUsage(_)));
        assert!(
            !has_token_usage,
            "token-usage observations must be suppressed even when counts are present"
        );
    }

    /// `fallback_histogram_name` prefixes the metric name with `"aiperf."` unless
    /// the name already starts with that prefix.
    #[test]
    fn fallback_metric_name_is_prefixed_unless_already_prefixed() {
        assert_eq!(
            fallback_histogram_name("output_sequence_length"),
            "aiperf.output_sequence_length"
        );
        assert_eq!(
            fallback_histogram_name("aiperf.custom_metric"),
            "aiperf.custom_metric"
        );
    }

    /// A fallback observation carries the frozen Python-default boundaries and
    /// not the boundary tuple of the four GenAI-mapped histograms.
    #[test]
    fn fallback_histograms_use_frozen_python_default_boundaries() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        // `OutputTokenCount` is a per-record catalog metric not in the GenAI-mapped set.
        record
            .metric_overrides
            .push((MetricTagId::OutputTokenCount, MetricValue::Finite(128.0)));
        let obs = collect(&record);
        let fallback = obs
            .iter()
            .find(|o| matches!(o.metric, LiveMetric::Fallback { .. }))
            .expect("a fallback observation must be emitted for OutputTokenCount");
        assert_eq!(
            fallback.boundaries,
            Some(FALLBACK_BOUNDARIES),
            "fallback boundaries must equal the frozen Python-default tuple"
        );
        assert_eq!(
            fallback.boundaries.unwrap(),
            &[
                0.0_f64, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 250.0, 500.0, 750.0, 1000.0, 2500.0,
                5000.0, 7500.0, 10000.0
            ],
        );
    }

    /// Absent (non-finite) metric values — analogous to boolean or nonnumeric values
    /// in the Python path — must not produce fallback histogram observations.
    #[test]
    fn boolean_and_nonnumeric_record_values_are_skipped_from_fallback_projection() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        // Inject a metric override with an absent value (the Rust equivalent of a
        // boolean/nonnumeric metric in the Python path).
        record
            .metric_overrides
            .push((MetricTagId::GoodRequestCount, MetricValue::Absent));
        let obs = collect(&record);
        let has_fallback = obs
            .iter()
            .any(|o| matches!(o.metric, LiveMetric::Fallback { .. }));
        assert!(
            !has_fallback,
            "an absent-valued metric override must not produce a fallback observation"
        );
    }

    #[test]
    fn credit_drop_latency_projects_admission_to_start_delay() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.turn_index = 0;
        record.credit_drop_ns = Some(900_000_000);

        assert!(collect(&record).iter().any(|observation| {
            matches!(
                observation,
                LiveObservation {
                    metric: LiveMetric::Fallback {
                        native_name: "credit_drop_latency",
                        ..
                    },
                    value: 100_000_000.0,
                    ..
                }
            )
        }));
    }

    #[test]
    fn credit_drop_latency_absent_on_continuation_turn() {
        // Matches Python's `credit_drop_latency` gating: only turn_index == 0
        // carries a `drop_perf_ns` capture; continuation turns emit nothing.
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.turn_index = 1;
        record.credit_drop_ns = Some(900_000_000);

        assert!(!collect(&record).iter().any(|observation| {
            matches!(
                observation,
                LiveObservation {
                    metric: LiveMetric::Fallback {
                        native_name: "credit_drop_latency",
                        ..
                    },
                    ..
                }
            )
        }));
    }

    #[test]
    fn http_receiving_projects_zero_for_single_chunk_response() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.last_content_ns = Some(2_000_000_000);
        record.http.receiving_ns = Some(0);

        assert!(collect(&record).iter().any(|observation| {
            matches!(
                observation,
                LiveObservation {
                    metric: LiveMetric::Fallback {
                        native_name: "http_req_receiving",
                        ..
                    },
                    value: 0.0,
                    ..
                }
            )
        }));
    }

    #[test]
    fn successful_record_projects_present_zero_reasoning_tool_and_video_metrics() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.last_content_ns = Some(2_000_000_000);
        record.tokens.reasoning = Some(0);
        record.tool_payload_tokens = Some(0);
        record.tool_call_count = Some(0);
        record.video_inference_seconds = Some(0.0);
        record.video_peak_memory_mb = Some(0.0);

        let observations = collect(&record);
        for name in [
            "reasoning_token_count",
            "tool_payload_tokens",
            "tool_call_count",
            "video_inference_time",
            "video_peak_memory",
        ] {
            assert!(
                observations.iter().any(|observation| {
                    matches!(
                        observation,
                        LiveObservation {
                            metric: LiveMetric::Fallback { native_name, .. },
                            value: 0.0,
                            ..
                        } if *native_name == name
                    )
                }),
                "present zero for {name} must be projected"
            );
        }
    }

    #[test]
    fn generated_fallback_fields_are_success_only_but_credit_delay_and_overrides_survive_errors() {
        let mut record = RecordIngest::minimal(1_000_000_000, 2_000_000_000, Phase::Profiling);
        record.errored = true;
        record.first_output_token_ns = Some(1_100_000_000);
        record.tokens.reasoning = Some(4);
        record.tool_payload_tokens = Some(3);
        record.tool_call_count = Some(2);
        record.audio_duration_s = Some(1.0);
        record.num_images = Some(1);
        record.video_inference_seconds = Some(2.0);
        record.video_peak_memory_mb = Some(3.0);
        record.http.receiving_ns = Some(4);
        record.credit_drop_ns = Some(900_000_000);
        record
            .metric_overrides
            .push((MetricTagId::OutputTokenCount, MetricValue::Finite(5.0)));

        let observations = collect(&record);
        for name in [
            "time_to_first_output_token",
            "reasoning_token_count",
            "tool_payload_tokens",
            "tool_call_count",
            "audio_duration",
            "num_images",
            "video_inference_time",
            "video_peak_memory",
            "http_req_receiving",
        ] {
            assert!(
                !observations.iter().any(|observation| {
                    matches!(
                        observation,
                        LiveObservation {
                            metric: LiveMetric::Fallback { native_name, .. },
                            ..
                        } if *native_name == name
                    )
                }),
                "generated fallback {name} must use metrics-store success eligibility"
            );
        }
        for name in ["credit_drop_latency", "output_token_count"] {
            assert!(
                observations.iter().any(|observation| {
                    matches!(
                        observation,
                        LiveObservation {
                            metric: LiveMetric::Fallback { native_name, .. },
                            ..
                        } if *native_name == name
                    )
                }),
                "{name} must retain its cross-outcome projection contract"
            );
        }
    }
}
