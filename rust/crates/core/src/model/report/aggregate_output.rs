// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed observations and confidence-aggregate values shared across run boundaries.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Declares the canonical summary-statistic vocabulary once: the enum, the
/// complete `SummaryStat::ALL` array and every artifact spelling all come from
/// this single list, so a statistic cannot be added to the enum without also
/// appearing in `ALL`.
macro_rules! summary_stat_vocabulary {
    ($( $(#[$doc:meta])* $variant:ident => $spelling:literal ),+ $(,)?) => {
        /// One statistic exposed by the canonical profile summary.
        #[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
        #[serde(rename_all = "lowercase")]
        pub enum SummaryStat {
            $( $(#[$doc])* $variant, )+
        }

        impl SummaryStat {
            /// Complete statistic vocabulary of the canonical summary format, in
            /// declaration order.
            pub const ALL: [Self; summary_stat_vocabulary!(@count $($variant)+)] =
                [ $( Self::$variant, )+ ];

            /// Stable flattened artifact spelling.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $( Self::$variant => $spelling, )+
                }
            }
        }
    };
    (@count $($variant:ident)+) => {
        <[()]>::len(&[ $( summary_stat_vocabulary!(@unit $variant) ),+ ])
    };
    (@unit $variant:ident) => { () };
}

summary_stat_vocabulary! {
    /// Arithmetic mean.
    Avg => "avg",
    /// Minimum observation.
    Min => "min",
    /// Maximum observation.
    Max => "max",
    /// Sum of observations.
    Sum => "sum",
    /// Number of observations.
    Count => "count",
    /// First percentile.
    P1 => "p1",
    /// Fifth percentile.
    P5 => "p5",
    /// Tenth percentile.
    P10 => "p10",
    /// Twenty-fifth percentile.
    P25 => "p25",
    /// Median.
    P50 => "p50",
    /// Seventy-fifth percentile.
    P75 => "p75",
    /// Ninetieth percentile.
    P90 => "p90",
    /// Ninety-fifth percentile.
    P95 => "p95",
    /// Ninety-ninth percentile.
    P99 => "p99",
    /// Within-run standard deviation.
    Std => "std",
}

#[cfg(test)]
mod summary_stat_tests {
    use std::collections::BTreeSet;

    use super::SummaryStat;

    #[test]
    fn all_lists_every_variant_with_a_distinct_spelling() {
        let spellings: BTreeSet<&str> = SummaryStat::ALL.iter().map(|stat| stat.as_str()).collect();
        assert_eq!(
            spellings.len(),
            SummaryStat::ALL.len(),
            "two statistics share an artifact spelling: {spellings:?}"
        );
    }
}

/// The finite statistics retained for one report metric.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SummaryMetricObservation {
    /// Unit copied from the finalized report.
    pub unit: String,
    /// Finite values keyed by their canonical summary statistic.
    pub stats: BTreeMap<SummaryStat, f64>,
}

/// Scenario verdict carried through successful, failed and cancelled terminals.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSubmission {
    /// Resolved scenario identifier.
    pub scenario: String,
    /// Static and runtime submission checks all passed.
    pub submission_valid: bool,
    /// Ordered, deduplicated reasons for an invalid submission.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub submission_invalid_reasons: Vec<String>,
}

impl ScenarioSubmission {
    /// Invalidate with one stable reason without duplicating earlier evidence.
    pub fn invalidate(&mut self, reason: impl Into<String>) {
        self.submission_valid = false;
        let reason = reason.into();
        if !self.submission_invalid_reasons.contains(&reason) {
            self.submission_invalid_reasons.push(reason);
        }
    }

    /// Union a later trial's verdict in execution order.
    pub fn merge(&mut self, other: &Self) {
        self.submission_valid &= other.submission_valid;
        for reason in &other.submission_invalid_reasons {
            self.invalidate(reason.clone());
        }
    }
}

/// Unevaluated scenario inputs carried across the child-terminal boundary.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSubmissionInputs {
    /// Static validator verdict, separate from runtime observations.
    pub validator_submission: ScenarioSubmission,
    /// Received responses, including errors and skipped context overflows.
    pub total_responses: u64,
    /// Metric-path and skip-path context overflows.
    pub context_overflow_count: u64,
    /// Early cancellation is independent of the overflow-rate threshold.
    pub was_cancelled: bool,
    /// Ordered runtime validation reasons, without derived overflow reasons.
    pub runtime_invalid_reasons: Vec<String>,
}

impl ScenarioSubmissionInputs {
    /// Pool counts and union the separate validator, cancellation and runtime channels.
    pub fn merge(&mut self, other: &Self) {
        self.validator_submission.merge(&other.validator_submission);
        self.total_responses = self.total_responses.saturating_add(other.total_responses);
        self.context_overflow_count = self
            .context_overflow_count
            .saturating_add(other.context_overflow_count);
        self.was_cancelled |= other.was_cancelled;
        for reason in &other.runtime_invalid_reasons {
            if !self.runtime_invalid_reasons.contains(reason) {
                self.runtime_invalid_reasons.push(reason.clone());
            }
        }
    }

    /// Evaluate once over run-local or pooled successful-run response counts.
    pub fn evaluate(&self, overflow_rate_limit: f64) -> ScenarioSubmission {
        let mut verdict = self.validator_submission.clone();
        if self.total_responses > 0
            && self.context_overflow_count as f64 / self.total_responses as f64
                > overflow_rate_limit
        {
            verdict.invalidate("context_overflow_rate_exceeded");
        }
        if self.was_cancelled {
            verdict.invalidate("run_cancelled");
        }
        for reason in &self.runtime_invalid_reasons {
            verdict.invalidate(reason.clone());
        }
        verdict
    }
}

/// Compact aggregation input derived from a finalized native report.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RunSummaryObservation {
    /// Exportable metrics in stable name order.
    pub metrics: BTreeMap<String, SummaryMetricObservation>,
    /// Unevaluated scenario inputs retained even for unsuccessful terminals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submission: Option<ScenarioSubmissionInputs>,
    /// Public dataset provenance copied into aggregate metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_provenance: Option<Value>,
}

/// Number semantics retained until a format-specific aggregate renderer runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AggregateNumber {
    /// An ordinary finite number.
    Finite(f64),
    /// Positive infinity, rendered differently from unavailable data in CSV.
    PositiveInfinity,
    /// Negative infinity, rendered differently from unavailable data in CSV.
    NegativeInfinity,
    /// A statistic that cannot be computed from the available sample count.
    Unavailable,
}

/// Confidence statistics for one flattened `metric_stat` pair.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfidenceMetric {
    /// Mean across finite run-level observations.
    pub mean: AggregateNumber,
    /// Sample standard deviation across runs.
    pub std: AggregateNumber,
    /// Minimum run-level observation.
    pub min: AggregateNumber,
    /// Maximum run-level observation.
    pub max: AggregateNumber,
    /// Signed coefficient of variation (`std / mean`).
    pub cv: AggregateNumber,
    /// Standard error.
    pub se: AggregateNumber,
    /// Lower Student-t confidence bound.
    pub ci_low: AggregateNumber,
    /// Upper Student-t confidence bound.
    pub ci_high: AggregateNumber,
    /// Student-t critical value.
    pub t_critical: AggregateNumber,
    /// Unit from the first finite observation in execution order.
    pub unit: String,
}

/// One unsuccessful scheduled trial retained in aggregate metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FailedTrial {
    /// Stable trial label.
    pub label: String,
    /// Redacted terminal diagnostic summary when one was available.
    pub error: Option<String>,
}

/// Complete confidence-aggregate projection consumed by artifact renderers.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfidenceAggregate {
    /// Total attempted runs, including failures and cancellations.
    pub num_runs: usize,
    /// Runs whose terminal carried a usable summary observation.
    pub num_successful_runs: usize,
    /// Failed or cancelled trials in execution order.
    pub failed_runs: Vec<FailedTrial>,
    /// Two-sided confidence level used for interval construction.
    pub confidence_level: f64,
    /// Successful run labels in execution order.
    pub run_labels: Vec<String>,
    /// Whether this is the degraded one-success pure-API representation.
    pub single_run: bool,
    /// Configured inter-trial cooldown represented in seconds.
    pub cooldown_seconds: f64,
    /// Flattened `metric_stat` outputs in stable name order.
    pub metrics: BTreeMap<String, ConfidenceMetric>,
    /// Unioned scenario verdict across every attempted trial.
    pub submission: Option<ScenarioSubmission>,
    /// Public dataset provenance shared by the attempted runs.
    pub dataset_provenance: Option<Value>,
}

/// Pooled per-request statistics for one metric across every contributing run.
#[derive(Clone, Debug, PartialEq)]
pub struct CollatedMetric {
    /// Population-wide statistics over every pooled request value.
    pub combined: CollatedCombined,
    /// Per-run contributions in execution order.
    pub per_run: Vec<CollatedRunMetric>,
}

/// Population-wide statistics for one collated metric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollatedCombined {
    /// Arithmetic mean of the pooled values.
    pub mean: f64,
    /// Sample standard deviation (`ddof = 1`); `0.0` for a single pooled value.
    pub std: f64,
    /// Median of the pooled values.
    pub p50: f64,
    /// Ninetieth percentile of the pooled values.
    pub p90: f64,
    /// Ninety-fifth percentile of the pooled values.
    pub p95: f64,
    /// Ninety-ninth percentile of the pooled values.
    pub p99: f64,
    /// Number of pooled request values.
    pub count: usize,
}

/// One run's contribution to a collated metric.
#[derive(Clone, Debug, PartialEq)]
pub struct CollatedRunMetric {
    /// Stable run label.
    pub label: String,
    /// Mean of this run's values for the metric.
    pub mean: f64,
    /// Number of this run's values for the metric.
    pub count: usize,
}

/// Complete collated-aggregate projection consumed by the collated JSON renderer.
///
/// Unlike [`ConfidenceAggregate`], which reduces each run to a summary value
/// before combining, this pools the individual per-request values of every run
/// into one population, so its percentiles describe the request distribution
/// rather than the run-to-run spread.
#[derive(Clone, Debug, PartialEq)]
pub struct CollatedAggregate {
    /// Total attempted runs, including failures and cancellations.
    pub num_runs: usize,
    /// Runs whose terminal reported success, whether or not records were read.
    pub num_successful_runs: usize,
    /// Failed or cancelled trials in execution order.
    pub failed_runs: Vec<FailedTrial>,
    /// Successful run labels in execution order.
    pub run_labels: Vec<String>,
    /// Configured inter-trial cooldown represented in seconds.
    pub cooldown_seconds: f64,
    /// Pooled metrics in stable name order.
    pub metrics: BTreeMap<String, CollatedMetric>,
}

impl CollatedAggregate {
    /// Pool the per-request samples of every successful run.
    ///
    /// `runs` carries one entry per successful run in execution order: its
    /// label and the per-metric values read from that run's record artifact. A
    /// successful run with no readable records still contributes its label but
    /// no samples. Metrics with no samples anywhere are omitted, and each
    /// metric's `per_run` list keeps execution order.
    pub fn from_runs(
        num_runs: usize,
        failed_runs: Vec<FailedTrial>,
        cooldown_seconds: f64,
        runs: Vec<(String, BTreeMap<String, Vec<f64>>)>,
    ) -> Self {
        let run_labels = runs
            .iter()
            .map(|(label, _)| label.clone())
            .collect::<Vec<_>>();
        let mut pooled = BTreeMap::<String, Vec<CollatedRunMetric>>::new();
        let mut populations = BTreeMap::<String, Vec<f64>>::new();
        for (label, samples) in &runs {
            for (metric, values) in samples {
                if values.is_empty() {
                    continue;
                }
                populations
                    .entry(metric.clone())
                    .or_default()
                    .extend_from_slice(values);
                pooled
                    .entry(metric.clone())
                    .or_default()
                    .push(CollatedRunMetric {
                        label: label.clone(),
                        mean: arithmetic_mean(values),
                        count: values.len(),
                    });
            }
        }
        let metrics = populations
            .into_iter()
            .filter_map(|(name, values)| {
                collated_combined(values).map(|combined| {
                    let per_run = pooled.remove(&name).unwrap_or_default();
                    (name, CollatedMetric { combined, per_run })
                })
            })
            .collect::<BTreeMap<_, _>>();
        Self {
            num_runs,
            num_successful_runs: run_labels.len(),
            failed_runs,
            run_labels,
            cooldown_seconds,
            metrics,
        }
    }
}

/// Arithmetic mean of a non-empty sample, `NaN` for an empty one.
fn arithmetic_mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Population statistics for a non-empty pooled sample.
///
/// The sample is taken by value so the percentile sort reuses its buffer: a
/// pooled collated population holds every per-request value of every run, so
/// copying it once more only to sort a duplicate is the dominant allocation on
/// this path. The mean and spread reduce the sample in pooled order first — that
/// summation order is part of the published value — and only then is the same
/// buffer sorted for the percentiles.
fn collated_combined(mut values: Vec<f64>) -> Option<CollatedCombined> {
    if values.is_empty() {
        return None;
    }
    let mean = arithmetic_mean(&values);
    let std = if values.len() > 1 {
        let squared = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>();
        (squared / (values.len() - 1) as f64).sqrt()
    } else {
        0.0
    };
    let count = values.len();
    values.sort_by(f64::total_cmp);
    let sorted = values.as_slice();
    Some(CollatedCombined {
        mean,
        std,
        p50: linear_percentile(sorted, 0.50),
        p90: linear_percentile(sorted, 0.90),
        p95: linear_percentile(sorted, 0.95),
        p99: linear_percentile(sorted, 0.99),
        count,
    })
}

/// Percentile over an ascending sample using linear interpolation between the
/// two nearest ranks, the reference collator's default (`numpy.percentile`
/// with `interpolation="linear"`).
fn linear_percentile(sorted: &[f64], quantile: f64) -> f64 {
    let last = sorted.len() - 1;
    if last == 0 {
        return sorted[0];
    }
    let position = last as f64 * quantile;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        return sorted[lower];
    }
    let fraction = position - lower as f64;
    sorted[lower] + fraction * (sorted[upper] - sorted[lower])
}

/// One authored sweep coordinate after its trials have been reduced.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepCellAggregate {
    /// Stable cell identity used to qualify failed trial labels.
    pub label: String,
    /// Full authored parameter paths in sweep iteration order.
    pub parameters: Vec<(String, Value)>,
    /// Total trials for this coordinate.
    pub num_runs: usize,
    /// Successful trials contributing to `metrics`.
    pub num_successful_runs: usize,
    /// Failed or cancelled trials in execution order.
    pub failed_runs: Vec<FailedTrial>,
    /// Per-cell confidence metrics, empty for a zero-success coordinate.
    pub metrics: BTreeMap<String, SweepMetricAggregate>,
}

impl SweepCellAggregate {
    /// Build one successful cell from its confidence aggregate.
    pub fn from_confidence(
        label: impl Into<String>,
        parameters: Vec<(String, Value)>,
        aggregate: ConfidenceAggregate,
    ) -> Self {
        Self {
            label: label.into(),
            parameters,
            num_runs: aggregate.num_runs,
            num_successful_runs: aggregate.num_successful_runs,
            failed_runs: aggregate.failed_runs,
            metrics: aggregate
                .metrics
                .into_iter()
                .map(|(name, metric)| (name, SweepMetricAggregate::Confidence(metric)))
                .collect(),
        }
    }

    /// Build a cell from one successful typed report observation.
    ///
    /// Metric identities remain unflattened and every accepted summary field
    /// remains available to recipe consumers. Failed trials are retained for
    /// the degraded one-success case.
    pub fn from_single_observation(
        label: impl Into<String>,
        parameters: Vec<(String, Value)>,
        observation: RunSummaryObservation,
        failed_runs: Vec<FailedTrial>,
    ) -> Self {
        Self {
            label: label.into(),
            parameters,
            num_runs: 1 + failed_runs.len(),
            num_successful_runs: 1,
            failed_runs,
            metrics: observation
                .metrics
                .into_iter()
                .map(|(name, metric)| (name, SweepMetricAggregate::SingleRun(metric)))
                .collect(),
        }
    }

    /// Build a zero-success cell while retaining every terminal trial.
    pub fn failed(
        label: impl Into<String>,
        parameters: Vec<(String, Value)>,
        failed_runs: Vec<FailedTrial>,
    ) -> Self {
        Self {
            label: label.into(),
            parameters,
            num_runs: failed_runs.len(),
            num_successful_runs: 0,
            failed_runs,
            metrics: BTreeMap::new(),
        }
    }
}

/// Per-cell sweep metric shape.
#[derive(Clone, Debug, PartialEq)]
pub enum SweepMetricAggregate {
    /// A flattened multi-trial metric/stat confidence aggregate.
    Confidence(ConfidenceMetric),
    /// An unflattened accepted single-trial summary metric.
    SingleRun(SummaryMetricObservation),
}

/// One public sweep parameter and its values in first-seen order.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepParameter {
    /// Collision-safe display name.
    pub name: String,
    /// Values observed across authored coordinates.
    pub values: Vec<Value>,
}

/// Per-coordinate metrics in a sweep aggregate.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepCombinationMetrics {
    /// Collision-safe display parameters for this coordinate.
    pub parameters: BTreeMap<String, Value>,
    /// Confidence metrics, empty when every trial failed or was cancelled.
    pub metrics: BTreeMap<String, SweepMetricAggregate>,
}

/// One selected optimum for a sweep objective.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepBestConfiguration {
    /// Coordinate parameters.
    pub parameters: BTreeMap<String, Value>,
    /// Finite objective value.
    pub metric: f64,
    /// Objective unit.
    pub unit: String,
}

/// Standard throughput and latency optima.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SweepBestConfigurations {
    /// Highest `request_throughput_avg` configuration when available.
    pub best_throughput: Option<SweepBestConfiguration>,
    /// Lowest common p99 latency configuration when available.
    pub best_latency_p99: Option<SweepBestConfiguration>,
}

/// Sweep metadata shared by JSON and CSV renderers.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepAggregateMetadata {
    /// Parameter names and first-seen values.
    pub sweep_parameters: Vec<SweepParameter>,
    /// Number of authored coordinates, including zero-success cells.
    pub num_combinations: usize,
    /// Largest number of attempted trials for any authored coordinate.
    pub num_trials_per_value: usize,
    /// Stable iteration-mode spelling.
    pub sweep_mode: String,
    /// Configured two-sided confidence level for per-cell aggregation.
    pub confidence_level: f64,
}

/// Complete typed sweep aggregate ready for artifact rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepAggregate {
    /// Total trials across every authored coordinate.
    pub num_runs: usize,
    /// Successful trials across every authored coordinate.
    pub num_successful_runs: usize,
    /// Every failed or cancelled trial, qualified by its cell label.
    pub failed_runs: Vec<FailedTrial>,
    /// Sweep metadata.
    pub metadata: SweepAggregateMetadata,
    /// All authored coordinates in execution order.
    pub per_combination_metrics: Vec<SweepCombinationMetrics>,
    /// Derived objective optima from valid cell aggregates.
    pub best_configurations: SweepBestConfigurations,
    /// Non-dominated coordinate parameters in deterministic order.
    pub pareto_optimal: Vec<BTreeMap<String, Value>>,
}

/// Invalid typed sweep input.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SweepAggregateError {
    /// No authored coordinates were provided.
    #[error("sweep aggregate requires at least one coordinate")]
    Empty,
    /// Iteration mode metadata was empty.
    #[error("sweep mode must not be empty")]
    EmptySweepMode,
    /// Confidence metadata was non-finite or outside the open unit interval.
    #[error("sweep confidence level must be finite and strictly between 0 and 1")]
    InvalidConfidenceLevel,
    /// A coordinate had no stable identity.
    #[error("sweep coordinate label must not be empty")]
    EmptyLabel,
    /// Two coordinates shared one identity.
    #[error("duplicate sweep coordinate label {0:?}")]
    DuplicateLabel(String),
    /// A parameter path was empty.
    #[error("sweep parameter name must not be empty")]
    EmptyParameter,
    /// A coordinate repeated one parameter path.
    #[error("sweep coordinate {label:?} repeats parameter {parameter:?}")]
    DuplicateParameter {
        /// Coordinate label.
        label: String,
        /// Repeated full parameter path.
        parameter: String,
    },
    /// A coordinate contained no trials.
    #[error("sweep coordinate {0:?} contains no trials")]
    EmptyAttempts(String),
    /// Success and failure counts did not account for every trial.
    #[error("sweep coordinate {0:?} attempt counts are inconsistent")]
    InconsistentAttemptCounts(String),
    /// A zero-success coordinate incorrectly carried metrics.
    #[error("zero-success sweep coordinate {0:?} must not carry metrics")]
    MetricsWithoutSuccess(String),
}

impl SweepAggregate {
    /// Validate configured metadata and cells, then derive their public
    /// projection and analysis.
    pub fn from_cells(
        sweep_mode: impl Into<String>,
        confidence_level: f64,
        cells: Vec<SweepCellAggregate>,
    ) -> Result<Self, SweepAggregateError> {
        if cells.is_empty() {
            return Err(SweepAggregateError::Empty);
        }
        let sweep_mode = sweep_mode.into();
        if sweep_mode.is_empty() {
            return Err(SweepAggregateError::EmptySweepMode);
        }
        if !confidence_level.is_finite() || !(0.0..1.0).contains(&confidence_level) {
            return Err(SweepAggregateError::InvalidConfidenceLevel);
        }

        let mut labels = BTreeSet::new();
        let mut parameter_names = Vec::new();
        let mut seen_parameter_names = BTreeSet::new();
        for cell in &cells {
            if cell.label.is_empty() {
                return Err(SweepAggregateError::EmptyLabel);
            }
            if !labels.insert(cell.label.clone()) {
                return Err(SweepAggregateError::DuplicateLabel(cell.label.clone()));
            }
            if cell.num_runs == 0 {
                return Err(SweepAggregateError::EmptyAttempts(cell.label.clone()));
            }
            if cell.num_successful_runs > cell.num_runs
                || cell.num_successful_runs + cell.failed_runs.len() != cell.num_runs
            {
                return Err(SweepAggregateError::InconsistentAttemptCounts(
                    cell.label.clone(),
                ));
            }
            if cell.num_successful_runs == 0 && !cell.metrics.is_empty() {
                return Err(SweepAggregateError::MetricsWithoutSuccess(
                    cell.label.clone(),
                ));
            }
            let mut cell_names = BTreeSet::new();
            for (name, _) in &cell.parameters {
                if name.is_empty() {
                    return Err(SweepAggregateError::EmptyParameter);
                }
                if !cell_names.insert(name.as_str()) {
                    return Err(SweepAggregateError::DuplicateParameter {
                        label: cell.label.clone(),
                        parameter: name.clone(),
                    });
                }
                // First-seen order is the published order; membership is a
                // set test, not a scan of every name seen so far.
                if seen_parameter_names.insert(name.as_str()) {
                    parameter_names.push(name.clone());
                }
            }
        }

        let display_names = collision_safe_display_names(&parameter_names);
        // One pass over every coordinate's parameters collects each name's
        // values in first-seen order. Scanning all coordinates once per name
        // instead is quadratic in the parameter count.
        let sweep_parameters = {
            let mut values_by_name = BTreeMap::<&str, Vec<Value>>::new();
            for cell in &cells {
                for (name, value) in &cell.parameters {
                    let values = values_by_name.entry(name.as_str()).or_default();
                    if !values.contains(value) {
                        values.push(value.clone());
                    }
                }
            }
            parameter_names
                .iter()
                .map(|name| SweepParameter {
                    name: display_names[name].clone(),
                    values: values_by_name.remove(name.as_str()).unwrap_or_default(),
                })
                .collect()
        };

        let num_runs = cells.iter().map(|cell| cell.num_runs).sum();
        let num_successful_runs = cells.iter().map(|cell| cell.num_successful_runs).sum();
        let num_trials_per_value = cells.iter().map(|cell| cell.num_runs).max().unwrap_or(0);
        let failed_runs = cells
            .iter()
            .flat_map(|cell| {
                cell.failed_runs.iter().map(|failed| FailedTrial {
                    label: format!("{}:{}", cell.label, failed.label),
                    error: failed.error.clone(),
                })
            })
            .collect();
        let per_combination_metrics = cells
            .into_iter()
            .map(|cell| SweepCombinationMetrics {
                parameters: cell
                    .parameters
                    .into_iter()
                    .map(|(name, value)| (display_names[&name].clone(), value))
                    .collect(),
                metrics: cell.metrics,
            })
            .collect::<Vec<_>>();
        let valid_cells = per_combination_metrics
            .iter()
            .filter(|cell| !cell.metrics.is_empty())
            .collect::<Vec<_>>();
        // Resolved once: both the optima and the frontier select over the same
        // common latency metric.
        let latency_metric = common_latency_metric(&valid_cells);
        let best_configurations = compute_best_configurations(&valid_cells, latency_metric);
        let pareto_optimal = compute_pareto(&valid_cells, latency_metric);

        Ok(Self {
            num_runs,
            num_successful_runs,
            failed_runs,
            metadata: SweepAggregateMetadata {
                sweep_parameters,
                num_combinations: per_combination_metrics.len(),
                num_trials_per_value,
                sweep_mode,
                confidence_level,
            },
            per_combination_metrics,
            best_configurations,
            pareto_optimal,
        })
    }

    /// Recompute the objective optima and the Pareto frontier over the rows at
    /// `indices`, in the given order, without rebuilding the aggregate.
    ///
    /// The SLA-policy pass needs the analysis of a *subset* of the coordinates
    /// it has already aggregated. Deriving it from the rows here avoids
    /// duplicating every cell just to feed [`Self::from_cells`] a second time.
    ///
    /// The optima and frontier match aggregating those cells directly for
    /// homogeneous sweeps, but the display names are not re-resolved: this path
    /// reuses the collision-safe names resolved over the full sweep, while
    /// `from_cells` would resolve them over the subset it receives. On a
    /// heterogeneous scenario sweep the two can therefore disagree in
    /// `best_configurations` and in the Pareto keys.
    #[must_use]
    pub fn analysis_over_rows(
        &self,
        indices: &[usize],
    ) -> (SweepBestConfigurations, Vec<BTreeMap<String, Value>>) {
        let rows = indices
            .iter()
            .filter_map(|index| self.per_combination_metrics.get(*index))
            .filter(|cell| !cell.metrics.is_empty())
            .collect::<Vec<_>>();
        let latency_metric = common_latency_metric(&rows);
        (
            compute_best_configurations(&rows, latency_metric),
            compute_pareto(&rows, latency_metric),
        )
    }
}

fn collision_safe_display_names(names: &[String]) -> BTreeMap<String, String> {
    let mut leaf_counts = BTreeMap::<&str, usize>::new();
    for name in names {
        *leaf_counts.entry(parameter_leaf(name)).or_default() += 1;
    }
    names
        .iter()
        .map(|name| {
            let leaf = parameter_leaf(name);
            let display = if leaf_counts[leaf] == 1 { leaf } else { name };
            (name.clone(), display.to_owned())
        })
        .collect()
}

fn parameter_leaf(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

fn finite_objective<'a>(
    cell: &'a SweepCombinationMetrics,
    metric: &str,
    stat: SummaryStat,
) -> Option<(f64, &'a str)> {
    let flattened = format!("{metric}_{}", stat.as_str());
    if let Some(SweepMetricAggregate::Confidence(metric)) = cell.metrics.get(&flattened) {
        return match metric.mean {
            AggregateNumber::Finite(value) if value.is_finite() => Some((value, &metric.unit)),
            _ => None,
        };
    }
    let SweepMetricAggregate::SingleRun(metric) = cell.metrics.get(metric)? else {
        return None;
    };
    metric
        .stats
        .get(&stat)
        .copied()
        .filter(|value| value.is_finite())
        .map(|value| (value, metric.unit.as_str()))
}

fn compute_best_configurations(
    cells: &[&SweepCombinationMetrics],
    latency_metric: Option<&'static str>,
) -> SweepBestConfigurations {
    // One pass per objective both requires every coordinate to carry the
    // objective (the `all` gate this replaces) and selects the best one, so each
    // coordinate's statistic — and the flattened key it allocates — is resolved
    // once instead of twice.
    //
    // A `try_fold` cannot express this: `Option`'s `Try::Output` is the payload,
    // not `Option<..>`, so the early exit would narrow the result to a plain
    // `SweepBestConfiguration`. The explicit loop keeps the gate and the
    // selection in one traversal, with the same `>=` keep-on-tie rule.
    let mut best_throughput: Option<SweepBestConfiguration> = None;
    for cell in cells {
        let Some((metric, unit)) = finite_objective(cell, "request_throughput", SummaryStat::Avg)
        else {
            // A coordinate missing the objective disqualifies the whole optima.
            best_throughput = None;
            break;
        };
        if matches!(&best_throughput, Some(best) if best.metric >= metric) {
            continue;
        }
        best_throughput = Some(SweepBestConfiguration {
            parameters: cell.parameters.clone(),
            metric,
            unit: unit.to_owned(),
        });
    }
    let best_latency_p99 = latency_metric.and_then(|metric_name| {
        cells
            .iter()
            .fold(None, |best: Option<SweepBestConfiguration>, cell| {
                let (metric, unit) = finite_objective(cell, metric_name, SummaryStat::P99)?;
                match best {
                    Some(best) if best.metric <= metric => Some(best),
                    _ => Some(SweepBestConfiguration {
                        parameters: cell.parameters.clone(),
                        metric,
                        unit: unit.to_owned(),
                    }),
                }
            })
    });
    SweepBestConfigurations {
        best_throughput,
        best_latency_p99,
    }
}

fn common_latency_metric(cells: &[&SweepCombinationMetrics]) -> Option<&'static str> {
    ["time_to_first_token", "request_latency"]
        .into_iter()
        .find(|metric| {
            cells
                .iter()
                .all(|cell| finite_objective(cell, metric, SummaryStat::P99).is_some())
        })
}

fn compute_pareto(
    cells: &[&SweepCombinationMetrics],
    latency_metric: Option<&'static str>,
) -> Vec<BTreeMap<String, Value>> {
    let Some(latency_metric) = latency_metric else {
        return Vec::new();
    };
    let points = cells
        .iter()
        .filter_map(|cell| {
            let throughput = finite_objective(cell, "request_throughput", SummaryStat::Avg)?.0;
            let latency = finite_objective(cell, latency_metric, SummaryStat::P99)?.0;
            Some((*cell, throughput, latency))
        })
        .collect::<Vec<_>>();
    if points.len() != cells.len() {
        return Vec::new();
    }
    let mut pareto = points
        .iter()
        .enumerate()
        .filter(|(index, (_, throughput, latency))| {
            !points
                .iter()
                .enumerate()
                .any(|(other_index, (_, other_throughput, other_latency))| {
                    if *index == other_index {
                        return false;
                    }
                    other_throughput >= throughput
                        && other_latency <= latency
                        && (other_throughput > throughput || other_latency < latency)
                })
        })
        .map(|(_, (cell, _, _))| cell.parameters.clone())
        .collect::<Vec<_>>();
    pareto.sort_by(compare_parameter_maps);
    pareto
}

fn compare_parameter_maps(
    left: &BTreeMap<String, Value>,
    right: &BTreeMap<String, Value>,
) -> Ordering {
    left.iter()
        .zip(right.iter())
        .find_map(|((left_name, left_value), (right_name, right_value))| {
            let ordering = left_name.cmp(right_name);
            (ordering != Ordering::Equal)
                .then_some(ordering)
                .or_else(|| {
                    let ordering = compare_json_values(left_value, right_value);
                    (ordering != Ordering::Equal).then_some(ordering)
                })
        })
        .unwrap_or_else(|| left.len().cmp(&right.len()))
}

fn compare_json_values(left: &Value, right: &Value) -> Ordering {
    match (left, right) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Bool(left), Value::Bool(right)) => left.cmp(right),
        (Value::Number(left), Value::Number(right)) => {
            left.as_f64().zip(right.as_f64()).map_or_else(
                || left.to_string().cmp(&right.to_string()),
                |(left, right)| left.total_cmp(&right),
            )
        }
        (Value::String(left), Value::String(right)) => left.cmp(right),
        _ => json_type_rank(left)
            .cmp(&json_type_rank(right))
            .then_with(|| left.to_string().cmp(&right.to_string())),
    }
}

fn json_type_rank(value: &Value) -> u8 {
    match value {
        Value::Null => 0,
        Value::Bool(_) => 1,
        Value::Number(_) => 2,
        Value::String(_) => 3,
        Value::Array(_) => 4,
        Value::Object(_) => 5,
    }
}

#[cfg(test)]
mod sweep_tests {
    use super::*;
    use serde_json::{Value, json};

    fn metric(mean: f64, unit: &str) -> ConfidenceMetric {
        ConfidenceMetric {
            mean: AggregateNumber::Finite(mean),
            std: AggregateNumber::Finite(1.0),
            min: AggregateNumber::Finite(mean - 1.0),
            max: AggregateNumber::Finite(mean + 1.0),
            cv: AggregateNumber::Finite(0.01),
            se: AggregateNumber::Finite(0.5),
            ci_low: AggregateNumber::Finite(mean - 2.0),
            ci_high: AggregateNumber::Finite(mean + 2.0),
            t_critical: AggregateNumber::Finite(4.302_652_73),
            unit: unit.to_owned(),
        }
    }

    fn successful_cell(
        label: &str,
        first: i64,
        second: i64,
        throughput: f64,
        latency: f64,
        failed_runs: Vec<FailedTrial>,
    ) -> SweepCellAggregate {
        let num_successful_runs = 2usize.saturating_sub(failed_runs.len());
        SweepCellAggregate::from_confidence(
            label,
            vec![
                ("phases.profiling.concurrency".to_owned(), json!(first)),
                ("client.concurrency".to_owned(), json!(second)),
            ],
            ConfidenceAggregate {
                dataset_provenance: None,

                submission: None,

                num_runs: 2,
                num_successful_runs,
                failed_runs,
                confidence_level: 0.95,
                run_labels: (0..num_successful_runs)
                    .map(|index| format!("run_{index:04}"))
                    .collect(),
                single_run: num_successful_runs == 1,
                cooldown_seconds: 0.0,
                metrics: BTreeMap::from([
                    (
                        "request_throughput_avg".to_owned(),
                        metric(throughput, "requests/sec"),
                    ),
                    ("time_to_first_token_p99".to_owned(), metric(latency, "ms")),
                ]),
            },
        )
    }

    #[test]
    fn sweep_builder_keeps_failed_cells_and_derives_collision_safe_parameters() {
        let cells = vec![
            successful_cell("cell-a", 1, 10, 100.0, 10.0, Vec::new()),
            successful_cell(
                "cell-b",
                2,
                20,
                200.0,
                20.0,
                vec![FailedTrial {
                    label: "run_0002".to_owned(),
                    error: Some("timeout".to_owned()),
                }],
            ),
            SweepCellAggregate::failed(
                "cell-c",
                vec![
                    ("phases.profiling.concurrency".to_owned(), json!(3)),
                    ("client.concurrency".to_owned(), json!(30)),
                ],
                vec![
                    FailedTrial {
                        label: "run_0001".to_owned(),
                        error: Some("cancelled".to_owned()),
                    },
                    FailedTrial {
                        label: "run_0002".to_owned(),
                        error: Some("unreachable".to_owned()),
                    },
                ],
            ),
        ];

        let sweep = SweepAggregate::from_cells("repeated", 0.9, cells).expect("valid sweep");

        assert_eq!((sweep.num_runs, sweep.num_successful_runs), (6, 3));
        assert_eq!(sweep.failed_runs.len(), 3);
        assert_eq!(sweep.metadata.num_trials_per_value, 2);
        assert_eq!(sweep.metadata.confidence_level, 0.9);
        assert_eq!(sweep.failed_runs[1].label, "cell-c:run_0001");
        assert_eq!(sweep.per_combination_metrics.len(), 3);
        assert!(sweep.per_combination_metrics[2].metrics.is_empty());
        assert_eq!(
            sweep.metadata.sweep_parameters,
            vec![
                SweepParameter {
                    name: "phases.profiling.concurrency".to_owned(),
                    values: vec![json!(1), json!(2), json!(3)],
                },
                SweepParameter {
                    name: "client.concurrency".to_owned(),
                    values: vec![json!(10), json!(20), json!(30)],
                },
            ]
        );
        assert_eq!(
            sweep.per_combination_metrics[0].parameters,
            BTreeMap::from([
                ("client.concurrency".to_owned(), json!(10)),
                ("phases.profiling.concurrency".to_owned(), json!(1)),
            ])
        );
    }

    #[test]
    fn sweep_builder_computes_best_configurations_and_pareto_from_valid_cells() {
        let sweep = SweepAggregate::from_cells(
            "independent",
            0.95,
            vec![
                successful_cell("cell-a", 1, 10, 100.0, 10.0, Vec::new()),
                successful_cell("cell-b", 2, 20, 200.0, 20.0, Vec::new()),
                SweepCellAggregate::failed(
                    "cell-c",
                    vec![
                        ("phases.profiling.concurrency".to_owned(), json!(3)),
                        ("client.concurrency".to_owned(), json!(30)),
                    ],
                    vec![FailedTrial {
                        label: "run_0001".to_owned(),
                        error: None,
                    }],
                ),
            ],
        )
        .expect("valid sweep");

        assert_eq!(
            sweep
                .best_configurations
                .best_throughput
                .as_ref()
                .expect("throughput")
                .metric,
            200.0
        );
        assert_eq!(
            sweep
                .best_configurations
                .best_latency_p99
                .as_ref()
                .expect("latency")
                .metric,
            10.0
        );
        assert_eq!(sweep.pareto_optimal.len(), 2);
        assert_eq!(
            sweep.pareto_optimal[0]["phases.profiling.concurrency"],
            Value::from(1)
        );
        assert_eq!(
            sweep.pareto_optimal[1]["phases.profiling.concurrency"],
            Value::from(2)
        );
    }

    /// Read one objective straight out of a raw per-variation record, with no
    /// call into the production analysis helpers.
    fn raw_objective(cell: &SweepCombinationMetrics, key: &str) -> Option<f64> {
        match cell.metrics.get(key)? {
            SweepMetricAggregate::Confidence(metric) => match metric.mean {
                AggregateNumber::Finite(value) if value.is_finite() => Some(value),
                _ => None,
            },
            SweepMetricAggregate::SingleRun(metric) => metric.stats.get(&SummaryStat::Avg).copied(),
        }
    }

    /// The required recomputed-vs-reported check: derive the optima and the
    /// frontier from `per_combination_metrics` alone and compare them with
    /// what the aggregate reports. Also asserts the frontier is genuinely
    /// non-dominated and complete.
    #[test]
    fn reported_optima_and_pareto_match_an_independent_recomputation() {
        let sweep = SweepAggregate::from_cells(
            "independent",
            0.95,
            vec![
                successful_cell("a", 1, 10, 100.0, 50.0, Vec::new()),
                successful_cell("b", 2, 20, 150.0, 80.0, Vec::new()),
                successful_cell("c", 3, 30, 140.0, 90.0, Vec::new()),
                successful_cell("d", 4, 40, 120.0, 40.0, Vec::new()),
                // Ties `b` on throughput; the first-seen row must win, matching
                // Python's `max`/`min` first-maximum rule.
                successful_cell("e", 5, 50, 150.0, 95.0, Vec::new()),
                successful_cell("f", 6, 60, 90.0, 30.0, Vec::new()),
            ],
        )
        .expect("valid sweep");
        let rows: Vec<&SweepCombinationMetrics> = sweep.per_combination_metrics.iter().collect();
        let throughput = |index: usize| raw_objective(rows[index], "request_throughput_avg");
        let latency = |index: usize| raw_objective(rows[index], "time_to_first_token_p99");

        // Independent argmax / argmin, first row wins a tie.
        let mut best_throughput = 0;
        let mut best_latency = 0;
        for index in 1..rows.len() {
            if throughput(index) > throughput(best_throughput) {
                best_throughput = index;
            }
            if latency(index) < latency(best_latency) {
                best_latency = index;
            }
        }
        let reported_throughput = sweep
            .best_configurations
            .best_throughput
            .as_ref()
            .expect("throughput optimum");
        assert_eq!(
            reported_throughput.metric,
            throughput(best_throughput).unwrap()
        );
        assert_eq!(
            reported_throughput.parameters,
            rows[best_throughput].parameters
        );
        let reported_latency = sweep
            .best_configurations
            .best_latency_p99
            .as_ref()
            .expect("latency optimum");
        assert_eq!(reported_latency.metric, latency(best_latency).unwrap());
        assert_eq!(reported_latency.parameters, rows[best_latency].parameters);

        // Independent frontier: non-dominated on (throughput MAX, latency MIN).
        let dominates = |left: usize, right: usize| {
            let (left_throughput, left_latency) = (throughput(left), latency(left));
            let (right_throughput, right_latency) = (throughput(right), latency(right));
            matches!(
                (left_throughput, left_latency, right_throughput, right_latency),
                (Some(lt), Some(ll), Some(rt), Some(rl))
                    if lt >= rt && ll <= rl && (lt > rt || ll < rl)
            )
        };
        let mut expected: Vec<String> = (0..rows.len())
            .filter(|&index| {
                !(0..rows.len()).any(|other| other != index && dominates(other, index))
            })
            .map(|index| serde_json::to_string(&rows[index].parameters).unwrap())
            .collect();
        expected.sort();
        let mut reported: Vec<String> = sweep
            .pareto_optimal
            .iter()
            .map(|parameters| serde_json::to_string(parameters).unwrap())
            .collect();
        reported.sort();
        assert_eq!(
            reported, expected,
            "reported frontier must equal the recomputed one"
        );

        // Every reported member is non-dominated, and the set is complete.
        for (index, parameters) in sweep.pareto_optimal.iter().enumerate() {
            let row = rows
                .iter()
                .position(|row| &row.parameters == parameters)
                .expect("frontier member is a real row");
            for other in 0..rows.len() {
                assert!(
                    other == row || !dominates(other, row),
                    "frontier member {index} is dominated by row {other}"
                );
            }
        }
    }

    #[test]
    fn sweep_builder_rejects_invalid_confidence_metadata() {
        let cell = successful_cell("cell-a", 1, 10, 100.0, 10.0, Vec::new());

        assert_eq!(
            SweepAggregate::from_cells("repeated", f64::NAN, vec![cell]),
            Err(SweepAggregateError::InvalidConfidenceLevel)
        );
    }

    #[test]
    fn single_observation_keeps_metric_identity_percentiles_count_and_sum() {
        let observation = RunSummaryObservation {
            dataset_provenance: None,

            submission: None,

            metrics: BTreeMap::from([
                (
                    "request_throughput".to_owned(),
                    SummaryMetricObservation {
                        unit: "requests/sec".to_owned(),
                        stats: BTreeMap::from([(SummaryStat::Avg, 125.0)]),
                    },
                ),
                (
                    "time_to_first_token".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: BTreeMap::from([
                            (SummaryStat::Avg, 12.0),
                            (SummaryStat::P95, 18.0),
                            (SummaryStat::P99, 20.0),
                            (SummaryStat::Count, 7.0),
                            (SummaryStat::Sum, 84.0),
                        ]),
                    },
                ),
            ]),
        };
        let cell = SweepCellAggregate::from_single_observation(
            "single",
            vec![("phases.profiling.concurrency".to_owned(), json!(4))],
            observation,
            Vec::new(),
        );

        let sweep =
            SweepAggregate::from_cells("independent", 0.95, vec![cell]).expect("valid sweep");

        let SweepMetricAggregate::SingleRun(metric) =
            &sweep.per_combination_metrics[0].metrics["time_to_first_token"]
        else {
            panic!("single observation must retain its unflattened metric block");
        };
        assert_eq!(metric.stats[&SummaryStat::P95], 18.0);
        assert_eq!(metric.stats[&SummaryStat::Count], 7.0);
        assert_eq!(metric.stats[&SummaryStat::Sum], 84.0);
        assert_eq!(
            sweep
                .best_configurations
                .best_throughput
                .as_ref()
                .expect("throughput")
                .metric,
            125.0
        );
        assert_eq!(
            sweep
                .best_configurations
                .best_latency_p99
                .as_ref()
                .expect("latency")
                .metric,
            20.0
        );
    }
}

#[cfg(test)]
mod collated_tests {
    use super::*;

    fn samples(entries: &[(&str, &[f64])]) -> BTreeMap<String, Vec<f64>> {
        entries
            .iter()
            .map(|(name, values)| ((*name).to_owned(), values.to_vec()))
            .collect()
    }

    #[test]
    fn pools_request_values_across_runs_and_keeps_execution_order() {
        let aggregate = CollatedAggregate::from_runs(
            3,
            vec![FailedTrial {
                label: "run_0002".to_owned(),
                error: Some("connection refused".to_owned()),
            }],
            0.5,
            vec![
                (
                    "run_0001".to_owned(),
                    samples(&[("latency", &[1.0, 3.0]), ("ttft", &[10.0])]),
                ),
                ("run_0003".to_owned(), samples(&[("latency", &[5.0])])),
            ],
        );

        assert_eq!((aggregate.num_runs, aggregate.num_successful_runs), (3, 2));
        assert_eq!(aggregate.run_labels, vec!["run_0001", "run_0003"]);
        assert_eq!(aggregate.cooldown_seconds, 0.5);
        let latency = &aggregate.metrics["latency"];
        assert_eq!(latency.combined.count, 3);
        assert_eq!(latency.combined.mean, 3.0);
        assert_eq!(latency.per_run[0].label, "run_0001");
        assert_eq!(latency.per_run[0].mean, 2.0);
        assert_eq!(latency.per_run[0].count, 2);
        assert_eq!(latency.per_run[1].label, "run_0003");
        assert_eq!(aggregate.metrics["ttft"].combined.count, 1);
        assert_eq!(aggregate.metrics["ttft"].combined.std, 0.0);
    }

    #[test]
    fn percentiles_interpolate_linearly_between_ranks() {
        // numpy.percentile([1,2,3,4], [50,90,95,99]) with linear interpolation.
        let aggregate = CollatedAggregate::from_runs(
            1,
            Vec::new(),
            0.0,
            vec![(
                "run_0001".to_owned(),
                samples(&[("latency", &[1.0, 2.0, 3.0, 4.0])]),
            )],
        );

        let combined = &aggregate.metrics["latency"].combined;
        assert_eq!(combined.p50, 2.5);
        assert!((combined.p90 - 3.7).abs() < 1e-12);
        assert!((combined.p95 - 3.85).abs() < 1e-12);
        assert!((combined.p99 - 3.97).abs() < 1e-12);
        assert!((combined.std - 1.290_994_448_735_801_6).abs() < 1e-12);
    }

    #[test]
    fn a_successful_run_without_records_keeps_its_label_but_no_samples() {
        let aggregate = CollatedAggregate::from_runs(
            2,
            Vec::new(),
            0.0,
            vec![
                ("run_0001".to_owned(), samples(&[("latency", &[2.0])])),
                ("run_0002".to_owned(), BTreeMap::new()),
            ],
        );

        assert_eq!(aggregate.run_labels, vec!["run_0001", "run_0002"]);
        assert_eq!(aggregate.metrics["latency"].per_run.len(), 1);
    }
}
