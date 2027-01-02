// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive SLA filters and window evaluation.
//!
//! This module implements metric families, aliases, nanosecond-to-millisecond
//! conversion, empty TTFT/ITL behavior, goodput quality gates, and operators.

use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};
use std::str::FromStr;

use aiperf_core::model::metrics::linear_distribution;
use serde::Serialize;

use crate::adaptive::error::AdaptiveError;
use crate::adaptive::window::{RequestSample, WindowStats};

/// One SLA-addressable metric, resolved once from its authored spelling.
///
/// Resolving once and matching exhaustively makes a new metric a compile error
/// at each site instead of a silently unhandled case.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SlaMetric {
    /// End-to-end request latency.
    RequestLatency,
    /// Time to first token.
    TimeToFirstToken,
    /// Inter-token latency.
    InterTokenLatency,
    /// Completed requests per second.
    RequestThroughput,
    /// Output tokens per second.
    OutputTokenThroughput,
    /// Quality-passing requests per second.
    Goodput,
    /// Quality-passing fraction of all requests.
    GoodputRatio,
    /// Completed fraction of all requests.
    SuccessRate,
    /// Errored percentage of completed-or-errored requests.
    ErrorRate,
    /// Cancelled fraction of all requests.
    CancellationRate,
}

impl SlaMetric {
    /// Resolve an authored metric spelling, including its accepted aliases.
    ///
    /// The accepted spellings live in one table
    /// ([`aiperf_core::model::metrics::canonical_sla_metric_tag`]) because the sweep
    /// post-processors resolve the same authored tag against a sweep
    /// aggregate's catalog-keyed metric map. A second copy here would let the
    /// two consumers disagree about what a tag names.
    fn from_tag(tag: &str) -> Option<Self> {
        Some(
            match aiperf_core::model::metrics::canonical_sla_metric_tag(tag)? {
                "request_latency" => Self::RequestLatency,
                "time_to_first_token" => Self::TimeToFirstToken,
                "inter_token_latency" => Self::InterTokenLatency,
                "request_throughput" => Self::RequestThroughput,
                "output_token_throughput" => Self::OutputTokenThroughput,
                "goodput" => Self::Goodput,
                "goodput_ratio" => Self::GoodputRatio,
                "success_rate" => Self::SuccessRate,
                "request_error_rate" => Self::ErrorRate,
                "cancellation_rate" => Self::CancellationRate,
                _ => return None,
            },
        )
    }

    /// Short spelling for diagnostics.
    ///
    /// Not the catalog tag: `RequestThroughput` reads as `throughput` here
    /// because that is the spelling a user is most likely to have authored,
    /// while the catalog column is `request_throughput`
    /// ([`aiperf_core::model::metrics::canonical_sla_metric_tag`]).
    const fn as_str(self) -> &'static str {
        match self {
            Self::RequestLatency => "request_latency",
            Self::TimeToFirstToken => "time_to_first_token",
            Self::InterTokenLatency => "inter_token_latency",
            Self::RequestThroughput => "throughput",
            Self::OutputTokenThroughput => "output_token_throughput",
            Self::Goodput => "goodput",
            Self::GoodputRatio => "goodput_ratio",
            Self::SuccessRate => "success_rate",
            Self::ErrorRate => "error_rate",
            Self::CancellationRate => "cancellation_rate",
        }
    }

    /// Whether this metric is measured per request, and so can gate goodput.
    const fn is_quality(self) -> bool {
        matches!(
            self,
            Self::RequestLatency | Self::TimeToFirstToken | Self::InterTokenLatency
        )
    }

    /// Whether this metric remains well-defined over a window that produced
    /// zero successful requests.
    ///
    /// True for the terminal-count rates, which divide error or cancellation
    /// counts by the window total rather than reading latency or throughput
    /// samples. When every filter targets one of these, an all-error or
    /// all-cancellation window is evaluable rather than discarded as
    /// inconclusive -- otherwise such an SLA config could never converge,
    /// because the controller would early-return on every saturated window.
    const fn is_zero_success_evaluable(self) -> bool {
        matches!(self, Self::ErrorRate | Self::CancellationRate)
    }
}

/// Return `true` when a zero-success window is nonetheless evaluable because its
/// terminal states (errors and/or cancellations) are fully covered by the
/// configured SLA filters. Mirrors Python
/// `AdaptiveScaleSLAEvaluator.can_evaluate_without_successes`.
///
/// Requires that (a) every filter is a zero-success rate metric, (b) the window
/// is not a mix of BOTH errors and cancellations (ambiguous which drove it),
/// and (c) whichever terminal class is present has a matching rate filter.
pub fn can_evaluate_without_successes(filters: &[SlaFilter], stats: &WindowStats) -> bool {
    if filters.is_empty()
        || !filters.iter().all(|f| {
            SlaMetric::from_tag(&f.metric_tag).is_some_and(SlaMetric::is_zero_success_evaluable)
        })
    {
        return false;
    }
    // A window that is simultaneously erroring and cancelling is ambiguous:
    // neither single rate filter can attribute the failure, so defer.
    if stats.errors > 0 && stats.cancelled > 0 {
        return false;
    }
    let has_error_rate_filter = filters
        .iter()
        .any(|f| SlaMetric::from_tag(&f.metric_tag) == Some(SlaMetric::ErrorRate));
    if stats.errors > 0 && !has_error_rate_filter {
        return false;
    }
    let has_cancellation_rate_filter = filters
        .iter()
        .any(|f| SlaMetric::from_tag(&f.metric_tag) == Some(SlaMetric::CancellationRate));
    !(stats.cancelled > 0 && !has_cancellation_rate_filter)
}

/// Statistic selected from an adaptive SLA metric.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SlaStat {
    /// Arithmetic average.
    Avg,
    /// Minimum observation.
    Min,
    /// Maximum observation.
    Max,
    /// First percentile.
    P1,
    /// Fifth percentile.
    P5,
    /// Tenth percentile.
    P10,
    /// Twenty-fifth percentile.
    P25,
    /// Median.
    P50,
    /// Seventy-fifth percentile.
    P75,
    /// Ninetieth percentile.
    P90,
    /// Ninety-fifth percentile.
    P95,
    /// Ninety-ninth percentile.
    P99,
}

impl SlaStat {
    fn percentile(self) -> Option<u32> {
        match self {
            Self::P1 => Some(1),
            Self::P5 => Some(5),
            Self::P10 => Some(10),
            Self::P25 => Some(25),
            Self::P50 => Some(50),
            Self::P75 => Some(75),
            Self::P90 => Some(90),
            Self::P95 => Some(95),
            Self::P99 => Some(99),
            Self::Avg | Self::Min | Self::Max => None,
        }
    }

    fn is_rate_stat(self) -> bool {
        matches!(self, Self::Avg | Self::Min | Self::Max)
    }
}

impl Display for SlaStat {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Avg => "avg",
            Self::Min => "min",
            Self::Max => "max",
            Self::P1 => "p1",
            Self::P5 => "p5",
            Self::P10 => "p10",
            Self::P25 => "p25",
            Self::P50 => "p50",
            Self::P75 => "p75",
            Self::P90 => "p90",
            Self::P95 => "p95",
            Self::P99 => "p99",
        })
    }
}

impl FromStr for SlaStat {
    type Err = AdaptiveError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "avg" => Ok(Self::Avg),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "p1" => Ok(Self::P1),
            "p5" => Ok(Self::P5),
            "p10" => Ok(Self::P10),
            "p25" => Ok(Self::P25),
            "p50" => Ok(Self::P50),
            "p75" => Ok(Self::P75),
            "p90" => Ok(Self::P90),
            "p95" => Ok(Self::P95),
            "p99" => Ok(Self::P99),
            other => Err(AdaptiveError::InvalidConfig(format!(
                "unsupported adaptive SLA statistic {other:?}"
            ))),
        }
    }
}

/// Comparison operator for an SLA filter.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SlaOp {
    /// Observed value must be strictly less than the threshold.
    Lt,
    /// Observed value must be less than or equal to the threshold.
    Le,
    /// Observed value must be strictly greater than the threshold.
    Gt,
    /// Observed value must be greater than or equal to the threshold.
    Ge,
}

impl Display for SlaOp {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        })
    }
}

impl FromStr for SlaOp {
    type Err = AdaptiveError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "lt" => Ok(Self::Lt),
            "le" => Ok(Self::Le),
            "gt" => Ok(Self::Gt),
            "ge" => Ok(Self::Ge),
            other => Err(AdaptiveError::InvalidConfig(format!(
                "unsupported adaptive SLA operator {other:?}"
            ))),
        }
    }
}

/// One conjunctive adaptive SLA constraint.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SlaFilter {
    /// Stable metric tag or supported alias.
    pub metric_tag: String,
    /// Statistic selected from the metric's window values.
    pub stat: SlaStat,
    /// Comparison operator.
    pub op: SlaOp,
    /// Finite comparison threshold in the metric's report unit.
    pub threshold: f64,
}

impl SlaFilter {
    /// Construct a filter, rejecting a blank tag or non-finite threshold.
    pub fn new(
        metric_tag: impl Into<String>,
        stat: SlaStat,
        op: SlaOp,
        threshold: f64,
    ) -> Result<Self, AdaptiveError> {
        let metric_tag = metric_tag.into();
        if metric_tag.trim().is_empty() {
            return Err(AdaptiveError::InvalidConfig(
                "adaptive SLA metric tag must not be blank".to_string(),
            ));
        }
        if !threshold.is_finite() {
            return Err(AdaptiveError::InvalidConfig(format!(
                "adaptive SLA threshold must be finite, got {threshold}"
            )));
        }
        Ok(Self {
            metric_tag,
            stat,
            op,
            threshold,
        })
    }
}

/// Evaluated SLA values keyed by `metric:stat:op:threshold`.
pub type SlaValues = BTreeMap<String, f64>;

/// Object-safe evaluation seam from a completed window to SLA values.
pub trait SlaEvaluator {
    /// Validate the complete filter set before a run starts.
    fn validate_filters(&self, filters: &[SlaFilter]) -> Result<(), AdaptiveError>;
    /// Stable artifact key for a filter.
    fn key(&self, filter: &SlaFilter) -> String;
    /// Evaluate every filter against one window.
    fn values(
        &self,
        filters: &[SlaFilter],
        stats: &WindowStats,
    ) -> Result<SlaValues, AdaptiveError>;
    /// Return true only when every filter passes.
    fn passes(&self, filters: &[SlaFilter], observed: &SlaValues) -> Result<bool, AdaptiveError>;
    /// Normalized positive-is-headroom margin for a single filter.
    fn margin(&self, filter: &SlaFilter, observed: Option<f64>) -> Option<f64>;
    /// Key of the tightest filter margin in `observed`.
    fn binding_key(&self, filters: &[SlaFilter], observed: &SlaValues) -> Option<String>;
}

/// Built-in evaluator for latency, throughput, goodput, and return-rate metric
/// families.
#[derive(Default)]
pub struct DefaultSlaEvaluator;

impl DefaultSlaEvaluator {
    fn value(
        &self,
        filter: &SlaFilter,
        stats: &WindowStats,
        filters: &[SlaFilter],
    ) -> Result<f64, AdaptiveError> {
        let metric = SlaMetric::from_tag(&filter.metric_tag)
            .ok_or_else(|| unsupported_metric(&filter.metric_tag))?;
        // Anything not measured per request is a window-level rate, and a rate
        // has no percentile to select.
        if !metric.is_quality() {
            validate_rate_stat(filter.stat, metric.as_str())?;
        }
        match metric {
            SlaMetric::RequestLatency => latency_value(stats.latency_samples(), filter.stat, false),
            SlaMetric::TimeToFirstToken => latency_value(stats.ttft_samples(), filter.stat, true),
            SlaMetric::InterTokenLatency => latency_value(stats.itl_samples(), filter.stat, true),
            SlaMetric::RequestThroughput => Ok(stats.throughput()),
            SlaMetric::OutputTokenThroughput => Ok(stats.output_token_throughput()),
            SlaMetric::Goodput => {
                if stats.elapsed_sec <= 0.0 {
                    return Ok(0.0);
                }
                Ok(good_request_count(stats, filters)? as f64 / stats.elapsed_sec)
            }
            SlaMetric::GoodputRatio => {
                if stats.total() == 0 {
                    return Ok(0.0);
                }
                Ok(good_request_count(stats, filters)? as f64 / stats.total() as f64)
            }
            SlaMetric::SuccessRate => Ok(if stats.total() == 0 {
                0.0
            } else {
                stats.completed() as f64 / stats.total() as f64
            }),
            SlaMetric::ErrorRate => {
                let completed = stats.completed() + stats.errors;
                Ok(if completed == 0 {
                    0.0
                } else {
                    100.0 * stats.errors as f64 / completed as f64
                })
            }
            SlaMetric::CancellationRate => Ok(if stats.total() == 0 {
                0.0
            } else {
                stats.cancelled as f64 / stats.total() as f64
            }),
        }
    }

    fn validate_single(&self, filter: &SlaFilter) -> Result<(), AdaptiveError> {
        aiperf_core::model::metrics::sla_metric::validate_adaptive_sla_filter(
            &filter.metric_tag,
            &filter.stat.to_string(),
            &filter.op.to_string(),
            filter.threshold,
        )
        .map_err(AdaptiveError::InvalidConfig)?;
        if SlaMetric::from_tag(&filter.metric_tag) == Some(SlaMetric::ErrorRate)
            && filter.threshold > 0.0
            && filter.threshold < 1.0
        {
            tracing::warn!(
                threshold = filter.threshold,
                "adaptive error_rate SLA thresholds are percentage points (1 means 1%), not fractions; multiply fraction thresholds by 100"
            );
        }
        Ok(())
    }

    /// Compare one already-evaluated observation to its filter.
    pub fn passes_single(filter: &SlaFilter, observed: f64) -> bool {
        match filter.op {
            SlaOp::Lt => observed < filter.threshold,
            SlaOp::Le => observed <= filter.threshold,
            SlaOp::Gt => observed > filter.threshold,
            SlaOp::Ge => observed >= filter.threshold,
        }
    }
}

impl SlaEvaluator for DefaultSlaEvaluator {
    fn validate_filters(&self, filters: &[SlaFilter]) -> Result<(), AdaptiveError> {
        if filters.is_empty() {
            return Err(AdaptiveError::InvalidConfig(
                "adaptive SLA filters are required".to_string(),
            ));
        }
        aiperf_core::model::metrics::sla_metric::validate_adaptive_sla_quality(
            filters.iter().map(|filter| filter.metric_tag.as_str()),
        )
        .map_err(AdaptiveError::InvalidConfig)?;
        for filter in filters {
            self.validate_single(filter)?;
        }
        Ok(())
    }

    fn key(&self, filter: &SlaFilter) -> String {
        format!(
            "{}:{}:{}:{}",
            filter.metric_tag, filter.stat, filter.op, filter.threshold
        )
    }

    fn values(
        &self,
        filters: &[SlaFilter],
        stats: &WindowStats,
    ) -> Result<SlaValues, AdaptiveError> {
        filters
            .iter()
            .map(|filter| Ok((self.key(filter), self.value(filter, stats, filters)?)))
            .collect()
    }

    fn passes(&self, filters: &[SlaFilter], observed: &SlaValues) -> Result<bool, AdaptiveError> {
        for filter in filters {
            let key = self.key(filter);
            let value = observed.get(&key).copied().ok_or_else(|| {
                AdaptiveError::Evaluation(format!("missing observed SLA value for {key}"))
            })?;
            if !Self::passes_single(filter, value) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn margin(&self, filter: &SlaFilter, observed: Option<f64>) -> Option<f64> {
        let observed = observed?;
        if filter.threshold == 0.0 {
            return None;
        }
        let denominator = filter.threshold.abs();
        Some(match filter.op {
            SlaOp::Lt | SlaOp::Le => (filter.threshold - observed) / denominator,
            SlaOp::Gt | SlaOp::Ge => (observed - filter.threshold) / denominator,
        })
    }

    fn binding_key(&self, filters: &[SlaFilter], observed: &SlaValues) -> Option<String> {
        filters
            .iter()
            .filter_map(|filter| {
                let key = self.key(filter);
                self.margin(filter, observed.get(&key).copied())
                    .map(|margin| (key, margin))
            })
            .min_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(key, _)| key)
    }
}

/// Reduce one window's nanosecond samples to a single statistic.
///
/// Takes the sample vector by value: percentile selection hands it straight to
/// the distribution kernel, which sorts in place, so an extra full copy of the
/// window is not made on every assessment tick.
fn latency_value(
    samples_ns: Vec<f64>,
    stat: SlaStat,
    empty_is_infinite: bool,
) -> Result<f64, AdaptiveError> {
    if samples_ns.is_empty() {
        if empty_is_infinite {
            return Ok(f64::INFINITY);
        }
        return Err(AdaptiveError::Evaluation(
            "request_latency SLA requires completed request samples".to_string(),
        ));
    }
    let value_ns = match stat {
        SlaStat::Avg => samples_ns.iter().sum::<f64>() / samples_ns.len() as f64,
        SlaStat::Min => samples_ns.iter().copied().fold(f64::INFINITY, f64::min),
        SlaStat::Max => samples_ns.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        percentile => {
            let Some(rank) = percentile.percentile() else {
                return Err(AdaptiveError::Evaluation(format!(
                    "request_latency SLA statistic {percentile:?} is not a percentile"
                )));
            };
            percentile_value(samples_ns, rank)?
        }
    };
    Ok(value_ns / 1_000_000.0)
}

fn percentile_value(samples: Vec<f64>, percentile: u32) -> Result<f64, AdaptiveError> {
    let running_sum = samples.iter().sum();
    let distribution = linear_distribution("adaptive_window", samples, running_sum, 0)
        .ok_or_else(|| AdaptiveError::Evaluation("percentile requires samples".to_string()))?;
    distribution
        .percentiles
        .get(&percentile)
        .and_then(|value| value.as_f64())
        .ok_or_else(|| {
            AdaptiveError::Evaluation(format!(
                "adaptive percentile p{percentile} is not in the metrics kernel band"
            ))
        })
}

fn validate_rate_stat(stat: SlaStat, metric: &str) -> Result<(), AdaptiveError> {
    if stat.is_rate_stat() {
        Ok(())
    } else {
        Err(AdaptiveError::InvalidConfig(format!(
            "unsupported {metric} SLA statistic {stat}"
        )))
    }
}

fn unsupported_metric(metric: &str) -> AdaptiveError {
    AdaptiveError::InvalidConfig(format!(
        "adaptive scale supports request_latency, time_to_first_token, inter_token_latency, request throughput, output_token_throughput, goodput, goodput_ratio, success_rate, error_rate, and cancellation_rate; got {metric:?}"
    ))
}

fn good_request_count(stats: &WindowStats, filters: &[SlaFilter]) -> Result<usize, AdaptiveError> {
    let quality_filters: Vec<(&SlaFilter, SlaMetric)> = filters
        .iter()
        .filter_map(|filter| {
            SlaMetric::from_tag(&filter.metric_tag)
                .filter(|metric| metric.is_quality())
                .map(|metric| (filter, metric))
        })
        .collect();
    if quality_filters.is_empty() {
        return Err(AdaptiveError::Evaluation(
            "quality goodput SLA requires at least one quality filter".to_string(),
        ));
    }

    // A quality metric the run never measured -- a TTFT gate on a non-streaming
    // run, say -- makes every request fail its filter, and goodput reads as a
    // legitimate zero the search then optimizes against. Refuse instead: the
    // gate is unanswerable, not failed.
    for (_, metric) in &quality_filters {
        if !stats.successful_requests.is_empty()
            && stats
                .successful_requests
                .iter()
                .all(|request| per_request_quality_value(request, *metric).is_none())
        {
            return Err(AdaptiveError::Evaluation(format!(
                "goodput SLA filters on {} but no successful request in the window measured it",
                metric.as_str()
            )));
        }
    }

    Ok(stats
        .successful_requests
        .iter()
        .filter(|request| {
            quality_filters.iter().all(|(filter, metric)| {
                per_request_quality_value(request, *metric)
                    .is_some_and(|value| DefaultSlaEvaluator::passes_single(filter, value))
            })
        })
        .count())
}

/// One request's observation of a quality metric, in milliseconds.
///
/// `None` means this request has no such measurement, not that the metric is
/// unknown -- resolution already happened in [`SlaMetric::from_tag`].
fn per_request_quality_value(request: &RequestSample, metric: SlaMetric) -> Option<f64> {
    match metric {
        SlaMetric::RequestLatency => Some(request.request_latency_ns as f64 / 1_000_000.0),
        SlaMetric::TimeToFirstToken => request.ttft_ns.map(|value| value as f64 / 1_000_000.0),
        SlaMetric::InterTokenLatency => request
            .inter_token_latency_ns
            .map(|value| value / 1_000_000.0),
        SlaMetric::RequestThroughput
        | SlaMetric::OutputTokenThroughput
        | SlaMetric::Goodput
        | SlaMetric::GoodputRatio
        | SlaMetric::SuccessRate
        | SlaMetric::ErrorRate
        | SlaMetric::CancellationRate => None,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use aiperf_core::clock::SimClock;
    use aiperf_core::dispatch::observer::CollectorObserver;
    use aiperf_core::model::exchange::dispatch::ObservedUsage;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    use aiperf_core::model::exchange::dispatch::RequestObserver;
    use uuid::Uuid;

    use super::*;
    use crate::adaptive::observer::AdaptiveObserver;
    use crate::adaptive::runtime::SharedWindowSampler;
    use crate::adaptive::window::TumblingWindowSampler;

    fn filter(metric: &str, stat: SlaStat, op: SlaOp, threshold: f64) -> SlaFilter {
        SlaFilter::new(metric, stat, op, threshold).unwrap()
    }

    fn sample(latency_ms: i64, ttft_ms: Option<i64>, itl_ms: Option<f64>) -> RequestSample {
        RequestSample {
            request_latency_ns: latency_ms * 1_000_000,
            ttft_ns: ttft_ms.map(|value| value * 1_000_000),
            inter_token_latency_ns: itl_ms.map(|value| value * 1_000_000.0),
            output_sequence_length: Some(8),
        }
    }

    fn zero_success_stats(errors: usize, cancelled: usize) -> WindowStats {
        WindowStats {
            successful_requests: vec![],
            errors,
            cancelled,
            elapsed_sec: 1.0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        }
    }

    #[test]
    fn zero_success_evaluable_for_error_rate_only_error_window() {
        let filters = vec![filter("error_rate", SlaStat::Avg, SlaOp::Le, 0.5)];
        assert!(can_evaluate_without_successes(
            &filters,
            &zero_success_stats(5, 0)
        ));
    }

    #[test]
    fn zero_success_evaluable_for_cancellation_rate_only_cancel_window() {
        let filters = vec![filter("cancellation_rate", SlaStat::Avg, SlaOp::Le, 0.5)];
        assert!(can_evaluate_without_successes(
            &filters,
            &zero_success_stats(0, 3)
        ));
    }

    #[test]
    fn zero_success_not_evaluable_when_latency_filter_present() {
        // A latency SLA cannot be evaluated with no successful samples.
        let filters = vec![
            filter("error_rate", SlaStat::Avg, SlaOp::Le, 0.5),
            filter("request_latency", SlaStat::Avg, SlaOp::Le, 100.0),
        ];
        assert!(!can_evaluate_without_successes(
            &filters,
            &zero_success_stats(5, 0)
        ));
    }

    #[test]
    fn zero_success_not_evaluable_for_mixed_error_and_cancel_window() {
        // Ambiguous: both terminal classes present, neither single rate filter
        // can attribute the failure.
        let filters = vec![
            filter("error_rate", SlaStat::Avg, SlaOp::Le, 0.5),
            filter("cancellation_rate", SlaStat::Avg, SlaOp::Le, 0.5),
        ];
        assert!(!can_evaluate_without_successes(
            &filters,
            &zero_success_stats(2, 2)
        ));
    }

    #[test]
    fn zero_success_not_evaluable_when_terminal_class_lacks_matching_filter() {
        // Errors present but only a cancellation_rate filter configured.
        let filters = vec![filter("cancellation_rate", SlaStat::Avg, SlaOp::Le, 0.5)];
        assert!(!can_evaluate_without_successes(
            &filters,
            &zero_success_stats(5, 0)
        ));
    }

    #[test]
    fn zero_success_not_evaluable_with_no_filters() {
        assert!(!can_evaluate_without_successes(
            &[],
            &zero_success_stats(5, 0)
        ));
    }

    #[test]
    fn latency_percentiles_reuse_the_metrics_linear_kernel() {
        let evaluator = DefaultSlaEvaluator;
        let sla = filter("request_latency", SlaStat::P95, SlaOp::Le, 100.0);
        let stats = WindowStats {
            successful_requests: vec![
                sample(10, None, None),
                sample(20, None, None),
                sample(30, None, None),
                sample(40, None, None),
                sample(50, None, None),
            ],
            errors: 0,
            cancelled: 0,
            elapsed_sec: 1.0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        };
        let values = evaluator
            .values(std::slice::from_ref(&sla), &stats)
            .unwrap();
        assert_eq!(values[&evaluator.key(&sla)], 48.0);
    }

    #[test]
    fn missing_ttft_and_itl_are_infinite_and_fail_upper_bounds() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("ttft", SlaStat::P95, SlaOp::Le, 25.0),
            filter("itl", SlaStat::P95, SlaOp::Le, 25.0),
        ];
        let stats = WindowStats {
            successful_requests: vec![sample(100, None, None)],
            errors: 0,
            cancelled: 0,
            elapsed_sec: 1.0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        };
        let values = evaluator.values(&filters, &stats).unwrap();
        assert!(values.values().all(|value| value.is_infinite()));
        assert!(!evaluator.passes(&filters, &values).unwrap());
    }

    #[test]
    fn goodput_is_per_request_quality_gated() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("request_latency", SlaStat::P95, SlaOp::Le, 100.0),
            filter("ttft", SlaStat::P95, SlaOp::Le, 30.0),
            filter("itl", SlaStat::P95, SlaOp::Le, 20.0),
            filter("goodput", SlaStat::Avg, SlaOp::Ge, 0.1),
        ];
        let stats = WindowStats {
            successful_requests: vec![
                sample(80, Some(20), Some(10.0)),
                sample(90, Some(35), Some(10.0)),
                sample(120, Some(20), Some(30.0)),
            ],
            errors: 0,
            cancelled: 0,
            elapsed_sec: 2.0,
            start_ns: 0,
            end_ns: 2_000_000_000,
        };
        let values = evaluator.values(&filters, &stats).unwrap();
        let goodput = &filters[3];
        assert_eq!(values[&evaluator.key(goodput)], 0.5);
    }

    /// Accepted difference: the Python AIPerf counts a request lacking a
    /// gated measurement as failing its quality filter, so goodput reads as a
    /// legitimate zero (an SLA miss). Native refuses to evaluate goodput over a
    /// quality metric no successful request in the window measured -- the gate
    /// is unanswerable, not failed -- and surfaces a typed evaluation error.
    #[test]
    fn goodput_over_a_quality_metric_no_request_measured_is_an_evaluation_error() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("ttft", SlaStat::P95, SlaOp::Le, 30.0),
            filter("goodput", SlaStat::Avg, SlaOp::Ge, 0.1),
        ];
        let stats = WindowStats {
            successful_requests: vec![sample(80, None, None), sample(90, None, None)],
            errors: 0,
            cancelled: 0,
            elapsed_sec: 1.0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        };
        match evaluator.values(&filters, &stats) {
            Err(AdaptiveError::Evaluation(message)) => assert!(
                message.contains("measured it") && message.contains("time_to_first_token"),
                "{message}"
            ),
            Err(_) => panic!("the unmeasured gate must be a typed evaluation error"),
            Ok(values) => panic!(
                "goodput over an unmeasured TTFT gate must not read as a zero: {} value(s)",
                values.len()
            ),
        }
    }

    #[test]
    fn explicit_empty_first_chunk_itl_passes_an_sla_the_osl_minus_one_divisor_would_reject() {
        // OSL 2 over a 400 ms decode window: the explicit-empty divisor is the
        // whole OSL (200 ms), not `OSL - 1` (400 ms). A 300 ms ITL SLA therefore
        // accepts the request, and its quality-gated goodput counts it.
        let observations = aiperf_core::model::exchange::dispatch::ObservedRequestScalars {
            credit_issued_ns: 0,
            dispatch_start_ns: Some(0),
            first_token_ns: Some(0),
            last_token_ns: Some(400_000_000),
            token_frame_count: 2,
            usage: aiperf_core::model::exchange::dispatch::ObservedUsage {
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(0),
                ..Default::default()
            },
            first_content_chunk_explicit_empty: true,
        };
        let sample = RequestSample::from_request_scalars(0, 0, &observations).unwrap();
        let stats = WindowStats {
            successful_requests: vec![sample],
            errors: 0,
            cancelled: 0,
            elapsed_sec: 1.0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        };
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("itl", SlaStat::Avg, SlaOp::Le, 300.0),
            filter("goodput", SlaStat::Avg, SlaOp::Ge, 0.5),
        ];
        let values = evaluator.values(&filters, &stats).unwrap();
        assert_eq!(values[&evaluator.key(&filters[0])], 200.0);
        assert_eq!(values[&evaluator.key(&filters[1])], 1.0);
        assert!(evaluator.passes(&filters, &values).unwrap());
    }

    #[test]
    fn callback_empty_opener_passes_a_300ms_sla_and_counts_goodput() {
        // The gate's callback shape, driven through the real adaptive tee: an
        // opted-in empty opener at 0 ms, real token frames at 50 and 450 ms,
        // OSL 2. True ITL is 450 / 2 = 225 ms, so a 300 ms SLA must accept the
        // request and its quality-gated goodput must count it. A callback path
        // that loses the opener timestamp and the divisor latch reports
        // (450 - 50) / (2 - 1) = 400 ms, rejects the request, and scores zero
        // goodput.
        let clock = Rc::new(SimClock::new());
        let sampler: SharedWindowSampler =
            Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
        let observer = AdaptiveObserver::new(
            Rc::new(CollectorObserver::new(false)),
            sampler.clone(),
            clock.clone(),
            0,
        );
        let uuid = Uuid::from_u128(0x269);
        observer.on_arrival(uuid, 0, 1, 2);
        observer.on_empty_content_frame(uuid, 0);
        observer.on_token(uuid, 50_000_000);
        observer.on_token(uuid, 450_000_000);
        observer.on_usage(
            uuid,
            ObservedUsage {
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(0),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(450_000_000);
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 450_000_000);
        let stats = sampler.borrow_mut().take(1_000_000_000);

        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("itl", SlaStat::Avg, SlaOp::Le, 300.0),
            filter("goodput", SlaStat::Avg, SlaOp::Ge, 0.5),
        ];
        let values = evaluator.values(&filters, &stats).unwrap();
        // Assert the SLA decision before its numeric value: both acceptance
        // and quality-gated goodput must reflect the request's true ITL.
        assert!(
            evaluator.passes(&filters, &values).unwrap(),
            "a 300 ms ITL SLA must accept a request whose true ITL is 225 ms; values: {values:?}"
        );
        assert_eq!(
            values[&evaluator.key(&filters[1])],
            1.0,
            "the accepted request counts toward quality-gated goodput"
        );
        assert_eq!(values[&evaluator.key(&filters[0])], 225.0);
    }

    #[test]
    fn rate_metric_units_and_denominators_remain_distinct() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("success_rate", SlaStat::Avg, SlaOp::Ge, 0.0),
            filter("error_rate", SlaStat::Avg, SlaOp::Le, 1.0),
            filter("cancellation_rate", SlaStat::Avg, SlaOp::Le, 1.0),
        ];
        let stats = WindowStats {
            successful_requests: vec![sample(10, None, None), sample(20, None, None)],
            errors: 1,
            cancelled: 1,
            elapsed_sec: 2.0,
            start_ns: 0,
            end_ns: 2_000_000_000,
        };
        let values = evaluator.values(&filters, &stats).unwrap();
        assert_eq!(values[&evaluator.key(&filters[0])], 0.5);
        assert_eq!(values[&evaluator.key(&filters[1])], 100.0 / 3.0);
        assert_eq!(values[&evaluator.key(&filters[2])], 0.25);
    }

    #[test]
    fn error_rate_matches_exported_percentage_unit_and_denominator() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("error_rate", SlaStat::Avg, SlaOp::Le, 1.0),
            filter("request_error_rate", SlaStat::Avg, SlaOp::Le, 1.0),
        ];
        let stats = WindowStats {
            successful_requests: vec![sample(10, None, None), sample(20, None, None)],
            errors: 1,
            cancelled: 1,
            elapsed_sec: 2.0,
            start_ns: 0,
            end_ns: 2_000_000_000,
        };

        let values = evaluator.values(&filters, &stats).unwrap();
        let expected = 100.0 / 3.0;
        assert_eq!(values[&evaluator.key(&filters[0])], expected);
        assert_eq!(values[&evaluator.key(&filters[1])], expected);
        assert!(!evaluator.passes(&filters, &values).unwrap());
    }

    #[test]
    fn error_rate_threshold_requires_percentage_point_domain() {
        let evaluator = DefaultSlaEvaluator;
        for threshold in [-1.0, 101.0] {
            let filter = filter("error_rate", SlaStat::Avg, SlaOp::Le, threshold);
            assert!(evaluator.validate_filters(&[filter]).is_err());
        }
        for threshold in [0.0, 0.05, 100.0] {
            let filter = filter("request_error_rate", SlaStat::Avg, SlaOp::Le, threshold);
            assert!(evaluator.validate_filters(&[filter]).is_ok());
        }
    }

    #[test]
    fn goodput_without_a_quality_filter_is_rejected() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![filter("goodput", SlaStat::Avg, SlaOp::Ge, 1.0)];
        assert!(evaluator.validate_filters(&filters).is_err());
    }

    #[test]
    fn output_token_throughput_and_goodput_ratio_follow_python_denominators() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("request_latency", SlaStat::P95, SlaOp::Le, 100.0),
            filter("output_token_throughput", SlaStat::Avg, SlaOp::Ge, 1.0),
            filter("goodput_ratio", SlaStat::Avg, SlaOp::Ge, 0.0),
        ];
        let mut good = sample(80, Some(10), Some(5.0));
        good.output_sequence_length = Some(20);
        let mut slow = sample(120, Some(10), Some(5.0));
        slow.output_sequence_length = Some(40);
        let stats = WindowStats {
            successful_requests: vec![good, slow],
            errors: 1,
            cancelled: 1,
            elapsed_sec: 2.0,
            start_ns: 0,
            end_ns: 2_000_000_000,
        };
        let values = evaluator.values(&filters, &stats).unwrap();
        assert_eq!(values[&evaluator.key(&filters[1])], 30.0);
        assert_eq!(values[&evaluator.key(&filters[2])], 0.25);
    }

    #[test]
    fn aliases_operators_and_binding_margin_are_conjunctive() {
        let evaluator = DefaultSlaEvaluator;
        let filters = vec![
            filter("ttft", SlaStat::Avg, SlaOp::Lt, 30.0),
            filter("tpot", SlaStat::Avg, SlaOp::Le, 20.0),
            filter("request_throughput", SlaStat::Max, SlaOp::Ge, 1.0),
        ];
        let stats = WindowStats {
            successful_requests: vec![sample(80, Some(20), Some(10.0))],
            errors: 0,
            cancelled: 0,
            elapsed_sec: 1.0,
            start_ns: 0,
            end_ns: 1_000_000_000,
        };
        let values = evaluator.values(&filters, &stats).unwrap();
        assert!(evaluator.passes(&filters, &values).unwrap());
        assert_eq!(
            evaluator.binding_key(&filters, &values),
            Some(evaluator.key(&filters[2])),
            "throughput sits exactly on its ge threshold and therefore binds"
        );

        let at_bound = filter("request_latency", SlaStat::Avg, SlaOp::Lt, 80.0);
        let observed = evaluator
            .values(std::slice::from_ref(&at_bound), &stats)
            .unwrap();
        assert!(
            !evaluator
                .passes(std::slice::from_ref(&at_bound), &observed)
                .unwrap()
        );
    }

    #[test]
    fn unsupported_rate_percentile_and_metric_are_rejected() {
        let evaluator = DefaultSlaEvaluator;
        assert!(
            evaluator
                .validate_filters(&[filter("throughput", SlaStat::P95, SlaOp::Ge, 1.0)])
                .is_err()
        );
        assert!(
            evaluator
                .validate_filters(&[filter("tokens", SlaStat::Avg, SlaOp::Ge, 1.0)])
                .is_err()
        );
    }
}
