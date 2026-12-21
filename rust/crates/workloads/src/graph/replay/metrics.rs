// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict timing normalization for recorded-agent replay.

use std::error::Error;
use std::fmt::{self, Display};

use serde::{Deserialize, Serialize};

use crate::graph::supplement::{TraceCallMeasurement, TraceTerminalSupplement};

/// The metric families replay-compare admits: `model_side` always travels with
/// endpoint identity attached; `tool_e2e` follows the topology decision matrix.
pub const REPLAY_METRIC_FAMILIES: [&str; 2] = ["model_side", "tool_e2e"];

/// Normalized values and validity diagnostics for one replay call.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReplayCallMetrics {
    /// Trace identity copied from the measurement.
    pub trace_id: String,
    /// Call ordinal copied from the measurement.
    pub call_index: usize,
    /// Safe raw end-to-end duration.
    pub raw_end_to_end_ms: f64,
    /// Safe raw inference duration.
    pub raw_inference_ms: f64,
    /// Safe raw generation duration.
    pub raw_generation_ms: f64,
    /// Observed input-token count; `None` when nothing was measured and carries
    /// no anomaly reason of its own, since normalization never consumes it.
    pub observed_isl: Option<u64>,
    /// Observed total output sequence length, reasoning tokens included.
    pub observed_osl: Option<u64>,
    /// Source output-token target, reasoning tokens included.
    pub target_osl: u64,
    /// Source prompt-token count when it is available.
    pub recorded_prompt_isl: Option<u64>,
    /// Ideal-prefix prompt growth attributed to this call.
    pub isl_delta: Option<u64>,
    /// Valid first-meaningful-output latency.
    pub ttft_ms: Option<f64>,
    /// Valid raw stream duration.
    pub stream_total_ms: Option<f64>,
    /// Normalized generation duration.
    pub normalized_generation_ms: Option<f64>,
    /// Normalized stream duration.
    pub normalized_stream_total_ms: Option<f64>,
    /// Normalized inference duration.
    pub normalized_inference_ms: Option<f64>,
    /// Normalized end-to-end duration.
    pub normalized_end_to_end_ms: Option<f64>,
    /// Structured invalidity and warning reasons in stable order.
    pub anomaly_reasons: Vec<String>,
    /// The timing-plausibility subset of [`Self::anomaly_reasons`] as typed
    /// reasons: negative or non-finite durations, TTFT/generation outside the
    /// enclosing stream, and implied generation above 10,000 tokens/second.
    /// These null the decomposed fields for the call; absent when the family did
    /// not fire.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timing_anomalies: Vec<TimingAnomalyReason>,
}

/// The timing-plausibility reason family: impossible timing decompositions.
/// Serialized as the replay-artifact contract's stable lowercase strings.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingAnomalyReason {
    /// A raw end-to-end, inference, or generation duration was negative.
    NegativeDuration,
    /// TTFT was absent, non-finite, or non-positive.
    InvalidTtft,
    /// The raw stream duration was absent, non-finite, or non-positive.
    InvalidStreamTotal,
    /// TTFT or the stream duration fell outside the enclosing inference window.
    StreamOutsideInference,
    /// TTFT plus generation did not reconstruct the stream duration.
    InconsistentStreamTiming,
    /// The implied generation rate exceeded 10,000 tokens per second.
    ImpossibleGenerationRate,
    /// Multiple output tokens were observed with no generation time.
    ZeroGenerationTime,
    /// A normalized duration came out non-finite.
    NonfiniteNormalization,
}

impl TimingAnomalyReason {
    /// The stable wire string this reason carries in `anomaly_reasons` and
    /// `timing_anomalies`; the serde serialization must match it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NegativeDuration => "negative_duration",
            Self::InvalidTtft => "invalid_ttft",
            Self::InvalidStreamTotal => "invalid_stream_total",
            Self::StreamOutsideInference => "stream_outside_inference",
            Self::InconsistentStreamTiming => "inconsistent_stream_timing",
            Self::ImpossibleGenerationRate => "impossible_generation_rate",
            Self::ZeroGenerationTime => "zero_generation_time",
            Self::NonfiniteNormalization => "nonfinite_normalization",
        }
    }
}

impl ReplayCallMetrics {
    /// Whether this call can contribute decomposed and normalized timings.
    pub fn is_valid(&self) -> bool {
        self.anomaly_reasons
            .iter()
            .all(|reason| reason == "observed_osl_below_half_target")
    }
}

/// Folded normalized metrics for one successful replay trace.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReplayTraceMetrics {
    /// Stable trace identity.
    pub trace_id: String,
    /// Per-call metrics in source-call order.
    pub calls: Vec<ReplayCallMetrics>,
    /// Aggregate normalized end-to-end time, absent after any invalidating
    /// anomaly (see [`ReplayCallMetrics::is_valid`]).
    pub normalized_end_to_end_ms: Option<f64>,
    /// Aggregate normalized inference time, absent after any invalidating anomaly.
    pub normalized_inference_ms: Option<f64>,
    /// Aggregate normalized generation time, absent after any invalidating anomaly.
    pub normalized_generation_ms: Option<f64>,
    /// Aggregate TTFT, absent after any invalidating anomaly.
    pub ttft_ms: Option<f64>,
    /// Aggregate ideal-prefix ISL growth.
    pub isl_delta: u64,
}

/// Error returned by strict replay normalization or artifact production.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayMetricsError(String);

impl ReplayMetricsError {
    /// Build an explicit replay-metrics failure.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for ReplayMetricsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for ReplayMetricsError {}

/// Injectable policy for comparable replay timing metrics.
pub trait ReplayMetricsPolicy: Send + Sync {
    /// Analyze one completed LLM call without mutating replay execution state.
    fn analyze_call(
        &self,
        measurement: &TraceCallMeasurement,
    ) -> Result<ReplayCallMetrics, ReplayMetricsError>;

    /// Fold ordered call metrics into one successful trace result.
    fn fold_trace(
        &self,
        calls: &[ReplayCallMetrics],
        trace: &TraceTerminalSupplement,
    ) -> Result<ReplayTraceMetrics, ReplayMetricsError>;
}

/// Stock strict normalization policy used by recorded-agent replay.
#[derive(Clone, Copy, Debug, Default)]
pub struct StockReplayMetricsPolicy;

/// Reason accumulator that keeps the typed timing-plausibility subset in
/// emission order, so a reason is classified where it is raised instead of by
/// matching wire strings after the fact.
#[derive(Default)]
struct CallReasons {
    /// Every invalidity and warning reason in stable emission order.
    all: Vec<String>,
    /// The timing-plausibility subset of `all`, in the same order.
    timing: Vec<TimingAnomalyReason>,
}

impl CallReasons {
    /// Record a non-timing invalidity or warning reason.
    fn push(&mut self, reason: &'static str) {
        self.all.push(reason.to_owned());
    }

    /// Record a timing-plausibility reason in both projections.
    fn push_timing(&mut self, reason: TimingAnomalyReason) {
        self.all.push(reason.as_str().to_owned());
        self.timing.push(reason);
    }
}

impl ReplayMetricsPolicy for StockReplayMetricsPolicy {
    fn analyze_call(
        &self,
        measurement: &TraceCallMeasurement,
    ) -> Result<ReplayCallMetrics, ReplayMetricsError> {
        for (name, value) in [
            ("raw_end_to_end_ms", measurement.raw_end_to_end_ms),
            ("raw_inference_ms", measurement.raw_inference_ms),
            ("raw_generation_ms", measurement.raw_generation_ms),
        ] {
            if !value.is_finite() {
                return Err(ReplayMetricsError::new(format!(
                    "{name} must be finite for replay artifacts"
                )));
            }
        }
        let mut reasons = CallReasons::default();
        if measurement.raw_end_to_end_ms < 0.0
            || measurement.raw_inference_ms < 0.0
            || measurement.raw_generation_ms < 0.0
        {
            reasons.push_timing(TimingAnomalyReason::NegativeDuration);
        }
        let ttft = finite_positive(
            measurement.ttft_ms,
            TimingAnomalyReason::InvalidTtft,
            &mut reasons,
        );
        let stream_total = finite_positive(
            measurement.stream_total_ms,
            TimingAnomalyReason::InvalidStreamTotal,
            &mut reasons,
        );
        if !measurement.has_meaningful_output {
            reasons.push("missing_meaningful_output");
        }
        if !measurement.has_done {
            reasons.push("missing_done");
        }
        // Absence invalidates the call outright; every guard below and the
        // decode-count normalization need a real measurement, so each one takes
        // the count out of the `Option` rather than assuming a value for it.
        match measurement.observed_osl {
            None => reasons.push("missing_observed_osl"),
            Some(observed_osl) => {
                if observed_osl > 0 && !measurement.has_required_usage {
                    reasons.push("missing_required_usage");
                }
                if observed_osl > 1 && measurement.raw_generation_ms <= 0.0 {
                    reasons.push_timing(TimingAnomalyReason::ZeroGenerationTime);
                }
            }
        }
        if let (Some(ttft), Some(stream_total)) = (ttft, stream_total) {
            if ttft > stream_total || stream_total > measurement.raw_inference_ms {
                reasons.push_timing(TimingAnomalyReason::StreamOutsideInference);
            }
            let generation = stream_total - ttft;
            if generation < 0.0 || (generation - measurement.raw_generation_ms).abs() > 1.0 {
                reasons.push_timing(TimingAnomalyReason::InconsistentStreamTiming);
            }
            if let Some(observed_osl) = measurement.observed_osl
                && observed_osl > 1
                && generation > 0.0
            {
                let decode_tokens = observed_osl.saturating_sub(1).max(1) as f64;
                if decode_tokens / (generation / 1_000.0) > 10_000.0 {
                    reasons.push_timing(TimingAnomalyReason::ImpossibleGenerationRate);
                }
            }
        }
        if let Some(observed_osl) = measurement.observed_osl
            && observed_osl >= 16
            && measurement.sse_event_count > 0
            && observed_osl / measurement.sse_event_count > 32
        {
            reasons.push("sparse_sse_events");
        }
        // An absent observed count is not an under-report, so both sides must be
        // real measurements.
        if let (Some(observed_isl), Some(recorded_isl)) =
            (measurement.observed_isl, measurement.recorded_prompt_isl)
        {
            let permitted = 128_u64.max(recorded_isl / 50);
            if observed_isl.saturating_add(permitted) < recorded_isl {
                reasons.push("server_isl_below_recorded_prompt");
            }
        }
        // Only meaningful against a real measurement; absence is already
        // reported as `missing_observed_osl`.
        if let Some(observed_osl) = measurement.observed_osl
            && measurement.target_osl > 0
            && observed_osl.saturating_mul(2) < measurement.target_osl
        {
            reasons.push("observed_osl_below_half_target");
        }

        let valid = reasons
            .all
            .iter()
            .all(|reason| reason == "observed_osl_below_half_target");
        let (
            normalized_generation_ms,
            normalized_stream_total_ms,
            normalized_inference_ms,
            normalized_end_to_end_ms,
        ) = if let (true, Some(observed_osl)) = (valid, measurement.observed_osl) {
            let observed_decode = observed_osl.saturating_sub(1).max(1) as f64;
            let target_decode = measurement.target_osl.saturating_sub(1) as f64;
            let normalized_generation =
                measurement.raw_generation_ms / observed_decode * target_decode;
            // `valid` holds here, so `InvalidTtft` was never raised and `ttft`
            // is a real measurement; the default is unreachable.
            let normalized_stream = ttft.unwrap_or_default() + normalized_generation;
            let normalized_inference = (measurement.raw_inference_ms
                - measurement.raw_generation_ms
                + normalized_generation)
                .max(0.0);
            let normalized_end_to_end = (measurement.raw_end_to_end_ms
                - measurement.raw_inference_ms
                + normalized_inference)
                .max(0.0);
            (
                Some(normalized_generation),
                Some(normalized_stream),
                Some(normalized_inference),
                Some(normalized_end_to_end),
            )
        } else {
            (None, None, None, None)
        };
        if [
            normalized_generation_ms,
            normalized_stream_total_ms,
            normalized_inference_ms,
            normalized_end_to_end_ms,
        ]
        .into_iter()
        .flatten()
        .any(|value| !value.is_finite())
        {
            reasons.push_timing(TimingAnomalyReason::NonfiniteNormalization);
        }
        let normalized = reasons
            .all
            .iter()
            .all(|reason| reason == "observed_osl_below_half_target");
        Ok(ReplayCallMetrics {
            trace_id: measurement.trace_id.clone(),
            call_index: measurement.call_index,
            raw_end_to_end_ms: measurement.raw_end_to_end_ms,
            raw_inference_ms: measurement.raw_inference_ms,
            raw_generation_ms: measurement.raw_generation_ms,
            observed_isl: measurement.observed_isl,
            observed_osl: measurement.observed_osl,
            target_osl: measurement.target_osl,
            recorded_prompt_isl: measurement.recorded_prompt_isl,
            isl_delta: None,
            ttft_ms: normalized.then_some(ttft).flatten(),
            stream_total_ms: normalized.then_some(stream_total).flatten(),
            normalized_generation_ms: normalized.then_some(normalized_generation_ms).flatten(),
            normalized_stream_total_ms: normalized.then_some(normalized_stream_total_ms).flatten(),
            normalized_inference_ms: normalized.then_some(normalized_inference_ms).flatten(),
            normalized_end_to_end_ms: normalized.then_some(normalized_end_to_end_ms).flatten(),
            timing_anomalies: reasons.timing,
            anomaly_reasons: reasons.all,
        })
    }

    fn fold_trace(
        &self,
        calls: &[ReplayCallMetrics],
        trace: &TraceTerminalSupplement,
    ) -> Result<ReplayTraceMetrics, ReplayMetricsError> {
        if calls.iter().any(|call| call.trace_id != trace.trace_id) {
            return Err(ReplayMetricsError::new(
                "replay call trace identity does not match terminal supplement",
            ));
        }
        let valid = calls.iter().all(ReplayCallMetrics::is_valid);
        Ok(ReplayTraceMetrics {
            trace_id: trace.trace_id.clone(),
            calls: calls
                .iter()
                .enumerate()
                .map(|(index, call)| ReplayCallMetrics {
                    isl_delta: call.recorded_prompt_isl.map(|recorded| {
                        if index == 0 {
                            recorded
                        } else {
                            recorded
                                .saturating_sub(calls[index - 1].recorded_prompt_isl.unwrap_or(0))
                        }
                    }),
                    ..call.clone()
                })
                .collect(),
            normalized_end_to_end_ms: valid
                .then(|| {
                    checked_option_sum(
                        calls.iter().map(|call| call.normalized_end_to_end_ms),
                        "normalized end-to-end",
                    )
                })
                .transpose()?
                .flatten(),
            normalized_inference_ms: valid
                .then(|| {
                    checked_option_sum(
                        calls.iter().map(|call| call.normalized_inference_ms),
                        "normalized inference",
                    )
                })
                .transpose()?
                .flatten(),
            normalized_generation_ms: valid
                .then(|| {
                    checked_option_sum(
                        calls.iter().map(|call| call.normalized_generation_ms),
                        "normalized generation",
                    )
                })
                .transpose()?
                .flatten(),
            ttft_ms: valid
                .then(|| checked_option_sum(calls.iter().map(|call| call.ttft_ms), "ttft"))
                .transpose()?
                .flatten(),
            isl_delta: calls
                .iter()
                .enumerate()
                .filter_map(|(index, call)| {
                    call.recorded_prompt_isl.map(|recorded| {
                        if index == 0 {
                            recorded
                        } else {
                            recorded
                                .saturating_sub(calls[index - 1].recorded_prompt_isl.unwrap_or(0))
                        }
                    })
                })
                .try_fold(0_u64, |total, delta| {
                    total.checked_add(delta).ok_or_else(|| {
                        ReplayMetricsError::new("replay ISL delta sum overflowed u64")
                    })
                })?,
        })
    }
}

fn checked_option_sum(
    values: impl IntoIterator<Item = Option<f64>>,
    name: &str,
) -> Result<Option<f64>, ReplayMetricsError> {
    let mut total = 0.0;
    for value in values {
        let Some(value) = value else { return Ok(None) };
        if !value.is_finite() {
            return Err(ReplayMetricsError::new(format!("{name} is non-finite")));
        }
        total += value;
        if !total.is_finite() {
            return Err(ReplayMetricsError::new(format!(
                "{name} overflowed to a non-finite value"
            )));
        }
    }
    Ok(Some(total))
}

fn finite_positive(
    value: Option<f64>,
    reason: TimingAnomalyReason,
    reasons: &mut CallReasons,
) -> Option<f64> {
    match value {
        Some(value) if value.is_finite() && value > 0.0 => Some(value),
        _ => {
            reasons.push_timing(reason);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_anomaly_reasons_keep_their_stable_wire_strings() {
        let expected = [
            (TimingAnomalyReason::NegativeDuration, "negative_duration"),
            (TimingAnomalyReason::InvalidTtft, "invalid_ttft"),
            (
                TimingAnomalyReason::InvalidStreamTotal,
                "invalid_stream_total",
            ),
            (
                TimingAnomalyReason::StreamOutsideInference,
                "stream_outside_inference",
            ),
            (
                TimingAnomalyReason::InconsistentStreamTiming,
                "inconsistent_stream_timing",
            ),
            (
                TimingAnomalyReason::ImpossibleGenerationRate,
                "impossible_generation_rate",
            ),
            (
                TimingAnomalyReason::ZeroGenerationTime,
                "zero_generation_time",
            ),
            (
                TimingAnomalyReason::NonfiniteNormalization,
                "nonfinite_normalization",
            ),
        ];
        for (reason, wire) in expected {
            assert_eq!(reason.as_str(), wire);
            assert_eq!(
                serde_json::to_value(reason).expect("timing reason serializes"),
                serde_json::json!(wire),
            );
            assert_eq!(
                serde_json::from_value::<TimingAnomalyReason>(serde_json::json!(wire))
                    .expect("timing reason deserializes"),
                reason,
            );
        }
    }

    #[test]
    fn raw_generation_must_match_stream_decomposition_within_tolerance() {
        for raw_generation_ms in [3.0, 5.0] {
            let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
            measurement.raw_generation_ms = raw_generation_ms;

            let metrics = StockReplayMetricsPolicy
                .analyze_call(&measurement)
                .expect("the inclusive one-millisecond tolerance is valid");

            assert!(metrics.is_valid(), "reasons={:?}", metrics.anomaly_reasons);
            assert!(metrics.timing_anomalies.is_empty());
            assert_eq!(metrics.normalized_generation_ms, Some(raw_generation_ms));
            assert_eq!(
                metrics.normalized_stream_total_ms,
                Some(4.0 + raw_generation_ms)
            );
        }
    }

    #[test]
    fn impossible_raw_generation_invalidates_call_and_trace_aggregates() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.raw_generation_ms = 100.0;

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("an inconsistent call still analyzes");

        assert_eq!(
            metrics.timing_anomalies,
            [TimingAnomalyReason::InconsistentStreamTiming]
        );
        assert!(!metrics.is_valid());
        assert_eq!(
            (
                metrics.ttft_ms,
                metrics.stream_total_ms,
                metrics.normalized_generation_ms,
                metrics.normalized_stream_total_ms,
                metrics.normalized_inference_ms,
                metrics.normalized_end_to_end_ms,
            ),
            (None, None, None, None, None, None)
        );

        let trace = TraceTerminalSupplement::new(
            "run".into(),
            "trajectory".into(),
            "trace-a".into(),
            0,
            "recorded_replay",
        );
        let folded = StockReplayMetricsPolicy
            .fold_trace(std::slice::from_ref(&metrics), &trace)
            .expect("an invalid call is excluded from aggregate timings");
        assert_eq!(
            (
                folded.normalized_generation_ms,
                folded.normalized_inference_ms,
                folded.normalized_end_to_end_ms,
                folded.ttft_ms,
            ),
            (None, None, None, None)
        );
    }

    #[test]
    fn timing_anomalies_are_the_typed_timing_subset_in_emission_order() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.has_done = false;
        measurement.raw_generation_ms = 0.0;
        measurement.stream_total_ms = Some(4.0);
        measurement.observed_osl = Some(4);
        measurement.target_osl = 8;

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("an anomalous call still analyzes");

        // `missing_done` is not a timing-plausibility reason, so it stays out of
        // the typed subset while the wire strings keep their emission order.
        assert_eq!(
            metrics.anomaly_reasons,
            ["missing_done", "zero_generation_time"]
        );
        assert_eq!(
            metrics.timing_anomalies,
            [TimingAnomalyReason::ZeroGenerationTime]
        );
        let wire = serde_json::to_value(&metrics).expect("call metrics serialize");
        assert_eq!(
            wire["timing_anomalies"],
            serde_json::json!(["zero_generation_time"])
        );
        assert!(!metrics.is_valid());
    }

    #[test]
    fn absent_observed_osl_invalidates_instead_of_normalizing_as_zero() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.observed_osl = None;
        measurement.target_osl = 800;

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("an absent count is an anomaly, not a hard error");

        assert_eq!(metrics.observed_osl, None);
        assert!(
            metrics
                .anomaly_reasons
                .contains(&"missing_observed_osl".to_owned()),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
        // A zero substitute would have produced this reason as well, and it is
        // the only non-invalidating one -- the call would then have normalized
        // against a decode count of 1.
        assert!(
            !metrics
                .anomaly_reasons
                .contains(&"observed_osl_below_half_target".to_owned()),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
        assert!(!metrics.is_valid());
        assert_eq!(metrics.normalized_end_to_end_ms, None);
        assert_eq!(metrics.normalized_generation_ms, None);
    }

    // The shape a completed call with an empty frame log produces under
    // client counting with no tokenizer count. There is no first token, so TTFT
    // and the generation span are absent. The observer reports no output count,
    // so OSL is absent too. Both absences are reported, and the call stays out of
    // every normalized timing instead of normalizing a synthesized zero decode.
    #[test]
    fn zero_frame_completed_call_reports_absent_ttft_and_osl() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.ttft_ms = None;
        measurement.raw_generation_ms = 0.0;
        measurement.sse_event_count = 0;
        measurement.observed_osl = None;
        measurement.target_osl = 800;

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("absent counts are anomalies, not hard errors");

        assert_eq!(metrics.observed_osl, None);
        for reason in ["invalid_ttft", "missing_observed_osl"] {
            assert!(
                metrics.anomaly_reasons.iter().any(|seen| seen == reason),
                "missing {reason}: reasons={:?}",
                metrics.anomaly_reasons
            );
        }
        assert!(
            metrics
                .timing_anomalies
                .contains(&TimingAnomalyReason::InvalidTtft)
        );
        assert!(!metrics.is_valid());
        assert_eq!(metrics.normalized_end_to_end_ms, None);
        assert_eq!(metrics.normalized_generation_ms, None);
    }

    #[test]
    fn measured_zero_observed_osl_stays_a_measurement() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.observed_osl = Some(0);
        measurement.has_required_usage = false;
        measurement.target_osl = 800;

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("a measured zero analyzes normally");

        assert_eq!(metrics.observed_osl, Some(0));
        assert!(
            !metrics
                .anomaly_reasons
                .contains(&"missing_observed_osl".to_owned()),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
        assert!(
            metrics
                .anomaly_reasons
                .contains(&"observed_osl_below_half_target".to_owned()),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
    }

    #[test]
    fn absent_observed_isl_does_not_accuse_the_server_of_under_reporting() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.observed_isl = None;
        measurement.recorded_prompt_isl = Some(2_000);

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("an absent count is not a hard error");

        assert_eq!(metrics.observed_isl, None);
        // Collapsing absence to zero put the call below every recorded prompt.
        assert!(
            !metrics
                .anomaly_reasons
                .contains(&"server_isl_below_recorded_prompt".to_owned()),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
        // Input accounting is not a term in the normalization math, so an
        // unmeasured input count costs the call nothing beyond the comparison
        // it made impossible.
        assert!(
            metrics.anomaly_reasons.is_empty(),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
        assert!(metrics.is_valid());
        assert!(metrics.normalized_end_to_end_ms.is_some());
    }

    #[test]
    fn measured_zero_observed_isl_still_reports_under_reporting() {
        let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
        measurement.observed_isl = Some(0);
        measurement.recorded_prompt_isl = Some(2_000);

        let metrics = StockReplayMetricsPolicy
            .analyze_call(&measurement)
            .expect("a measured zero analyzes normally");

        assert_eq!(metrics.observed_isl, Some(0));
        assert!(
            metrics
                .anomaly_reasons
                .contains(&"server_isl_below_recorded_prompt".to_owned()),
            "reasons={:?}",
            metrics.anomaly_reasons
        );
    }
}
