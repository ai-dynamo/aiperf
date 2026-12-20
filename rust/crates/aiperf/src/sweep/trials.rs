// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure profile-trial aggregation and convergence policy.
//!
//! This module owns no process, report, or artifact IO. The profile frontend
//! supplies typed terminal observations and the export plane publishes the
//! aggregate only after this module's success-count policy admits it.

use std::collections::BTreeMap;
use std::path::PathBuf;

use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::ConfidenceAggregate;
use aiperf_core::model::report::aggregate_output::ConfidenceMetric;
use aiperf_core::model::report::aggregate_output::FailedTrial;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::statistics::finite_sample_moments;
use aiperf_core::model::report::statistics::student_t_critical;
use aiperf_core::model::report::statistics::two_sample_ks_p_value;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Terminal result of one scheduled profile trial.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileRunOutcome {
    /// The child committed a report and returned its typed summary projection.
    Succeeded(RunSummaryObservation),
    /// The child failed before producing a usable observation.
    Failed { error: Option<String> },
    /// The child acknowledged cancellation before a usable observation.
    Cancelled { error: Option<String> },
}

/// One trial's stable scheduler identity and terminal observation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileRunResult {
    /// Zero-based trial index within its variation.
    pub zero_based_index: u32,
    /// Stable user-visible run label.
    pub label: String,
    /// Per-trial artifact directory, retained even when aggregation fails.
    pub artifact_dir: PathBuf,
    /// Typed terminal outcome.
    pub outcome: ProfileRunOutcome,
    /// Separate scenario inputs survive unsuccessful trial outcomes.
    pub submission: Option<aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs>,
}

/// Closed convergence criterion selected by the profile CLI.
#[derive(Clone, Debug)]
pub enum ConvergenceSpec {
    /// Stop when the relative two-sided Student-t interval width is small enough.
    CiWidth {
        metric: String,
        stat: SummaryStat,
        threshold: f64,
        confidence_level: f64,
        min_runs: u32,
    },
    /// Stop when the relative sample coefficient of variation is small enough.
    Cv {
        metric: String,
        stat: SummaryStat,
        threshold: f64,
        min_runs: u32,
    },
    /// Record-distribution convergence is evaluated only once bounded record
    /// samples are available to the scheduler.
    Distribution {
        metric: String,
        threshold: f64,
        min_runs: u32,
    },
}

/// Why an adaptive convergence check did or did not stop scheduling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConvergenceReason {
    /// Too few successful finite samples have been observed.
    InsufficientUsableRuns,
    /// The selected summary observation was absent or non-finite.
    MissingObservation,
    /// The selected samples have a zero mean, so relative convergence is undefined.
    ZeroMean,
    /// The finite samples are so extreme that their mean or dispersion overflows,
    /// so no truthful relative spread exists.
    StatisticUnavailable,
    /// The selected criterion did not meet its strict threshold.
    ThresholdNotMet,
    /// The strict convergence comparison succeeded.
    ThresholdMet,
    /// This scheduler invocation has no bounded record sample source.
    RecordSamplesUnavailable,
    /// The bounded record samples cannot form a two-sample KS comparison.
    InsufficientDistributionSamples,
}

/// Pure result of evaluating one closed convergence criterion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvergenceDecision {
    /// Whether the scheduler may stop this coordinate early.
    pub converged: bool,
    /// Successful finite observations usable by the selected criterion.
    pub usable_runs: usize,
    /// Stable explanation suitable for scheduler diagnostics and tests.
    pub reason: ConvergenceReason,
}

impl ProfileRunResult {
    /// Retain terminal inputs without treating failed counts as successful samples.
    pub fn with_submission(
        mut self,
        submission: Option<aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs>,
    ) -> Self {
        self.submission = submission;
        self
    }

    /// Build a successful trial result.
    pub fn succeeded(
        zero_based_index: u32,
        label: impl Into<String>,
        artifact_dir: PathBuf,
        summary: RunSummaryObservation,
    ) -> Self {
        Self {
            zero_based_index,
            label: label.into(),
            artifact_dir,
            submission: summary.submission.clone(),
            outcome: ProfileRunOutcome::Succeeded(summary),
        }
    }

    /// Build a failed trial result.
    pub fn failed(
        zero_based_index: u32,
        label: impl Into<String>,
        artifact_dir: PathBuf,
        error: Option<String>,
    ) -> Self {
        Self {
            zero_based_index,
            label: label.into(),
            artifact_dir,
            outcome: ProfileRunOutcome::Failed { error },
            submission: None,
        }
    }

    /// Build a cancelled trial result.
    pub fn cancelled(
        zero_based_index: u32,
        label: impl Into<String>,
        artifact_dir: PathBuf,
        error: Option<String>,
    ) -> Self {
        Self {
            zero_based_index,
            label: label.into(),
            artifact_dir,
            outcome: ProfileRunOutcome::Cancelled { error },
            submission: None,
        }
    }
}

/// Whether the completed execution may enter confidence and sweep aggregation.
///
/// A single successful run is meaningful only when no sibling run failed. Once
/// two runs succeed, failed siblings remain in the aggregate and do not block
/// publication, matching the public multi-run completion contract.
pub fn should_aggregate_runs(successful_runs: usize, failed_runs: usize) -> bool {
    successful_runs >= 2 || (successful_runs == 1 && failed_runs == 0)
}

/// Aggregate successful terminal observations while retaining failed trials
/// in execution order. The pure API permits its documented degraded
/// single-success result; the public profile scheduler applies the stricter
/// top-level publication gate.
pub fn aggregate_confidence(
    results: &[ProfileRunResult],
    confidence_level: f64,
    cooldown_seconds: f64,
) -> Result<ConfidenceAggregate> {
    ensure!(
        confidence_level.is_finite() && confidence_level > 0.0 && confidence_level < 1.0,
        "confidence level must be finite and strictly between 0 and 1"
    );
    ensure!(
        cooldown_seconds.is_finite() && cooldown_seconds >= 0.0,
        "cooldown seconds must be finite and non-negative"
    );
    let mut observations = BTreeMap::<String, (String, Vec<f64>)>::new();
    let mut failed_runs = Vec::new();
    let mut run_labels = Vec::new();
    let mut dataset_provenance = None;
    let submission_inputs = pooled_submission_inputs(results);
    for result in results {
        match &result.outcome {
            ProfileRunOutcome::Succeeded(summary) => {
                if dataset_provenance.is_none() {
                    dataset_provenance = summary.dataset_provenance.clone();
                }
                run_labels.push(result.label.clone());
                for (metric, observation) in &summary.metrics {
                    for (stat, value) in &observation.stats {
                        if *stat == SummaryStat::Count {
                            // Python's public confidence STAT_KEYS excludes
                            // count: it is a per-run cardinality, not a
                            // statistical result to aggregate across trials.
                            continue;
                        }
                        if !value.is_finite() {
                            continue;
                        }
                        let key = format!("{metric}_{}", stat.as_str());
                        let entry = observations
                            .entry(key)
                            .or_insert_with(|| (observation.unit.clone(), Vec::new()));
                        entry.1.push(*value);
                    }
                }
            }
            ProfileRunOutcome::Failed { error } | ProfileRunOutcome::Cancelled { error } => {
                failed_runs.push(FailedTrial {
                    label: result.label.clone(),
                    error: error.clone(),
                });
            }
        }
    }
    let num_successful_runs = run_labels.len();
    if num_successful_runs == 0 {
        bail!("cannot aggregate profile trials without a successful terminal observation");
    }
    let single_run = num_successful_runs == 1;
    let metrics = observations
        .into_iter()
        .filter_map(|(name, (unit, values))| {
            confidence_metric(&values, &unit, confidence_level, single_run)
                .transpose()
                .map(|metric| metric.map(|metric| (name, metric)))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(ConfidenceAggregate {
        dataset_provenance,

        num_runs: results.len(),
        num_successful_runs,
        failed_runs,
        confidence_level,
        run_labels,
        single_run,
        cooldown_seconds,
        metrics,
        submission: submission_inputs.map(|inputs| {
            inputs.evaluate(aiperf_results::export::genai_perf::context_overflow_rate_limit())
        }),
    })
}

fn pooled_submission_inputs(
    results: &[ProfileRunResult],
) -> Option<aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs> {
    let mut pool: Option<aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs> =
        None;
    for result in results {
        if let Some(inputs) = &result.submission {
            let mut inputs = inputs.clone();
            if !matches!(&result.outcome, ProfileRunOutcome::Succeeded(_)) {
                inputs.total_responses = 0;
                inputs.context_overflow_count = 0;
            }
            match &mut pool {
                Some(pool) => pool.merge(&inputs),
                None => pool = Some(inputs),
            }
        }
    }
    pool
}

/// Fold plan facts into the validator channel before evaluating runtime facts.
pub fn stamp_plan_submission(
    aggregate: &mut ConfidenceAggregate,
    results: &[ProfileRunResult],
    scenario: Option<&str>,
    is_sweep: bool,
) {
    let Some(scenario) = scenario else { return };
    let mut inputs = pooled_submission_inputs(results).unwrap_or_else(|| {
        aiperf_core::model::report::aggregate_output::ScenarioSubmissionInputs {
            validator_submission:
                aiperf_core::model::report::aggregate_output::ScenarioSubmission {
                    scenario: scenario.to_owned(),
                    submission_valid: true,
                    submission_invalid_reasons: Vec::new(),
                },
            ..Default::default()
        }
    });
    if aiperf_workloads::agentx::scenario::get_scenario(scenario).is_none() {
        inputs.validator_submission.submission_valid = false;
        inputs.validator_submission.submission_invalid_reasons =
            vec!["scenario_reresolve_failed".to_owned()];
    }
    if is_sweep {
        inputs
            .validator_submission
            .invalidate("scenario_with_sweep");
    }
    aggregate.submission =
        Some(inputs.evaluate(aiperf_results::export::genai_perf::context_overflow_rate_limit()));
}

fn confidence_metric(
    values: &[f64],
    unit: &str,
    confidence_level: f64,
    single_run: bool,
) -> Result<Option<ConfidenceMetric>> {
    let Some(moments) = finite_sample_moments(values.iter().copied()) else {
        let (count, min, max) = values
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(
                (0usize, f64::INFINITY, f64::NEG_INFINITY),
                |(count, min, max), value| (count + 1, min.min(value), max.max(value)),
            );
        if count == 0 {
            return Ok(None);
        }
        let t_critical = student_t_critical(confidence_level, count - 1)
            .map_err(|error| anyhow::anyhow!(error))?;
        // Finite observations remain useful even when their running mean
        // overflows. Retain the metric and its range, with every statistic
        // derived from the unavailable mean or dispersion explicitly absent.
        return Ok(Some(ConfidenceMetric {
            mean: AggregateNumber::Unavailable,
            std: AggregateNumber::Unavailable,
            min: AggregateNumber::Finite(min),
            max: AggregateNumber::Finite(max),
            cv: AggregateNumber::Unavailable,
            se: AggregateNumber::Unavailable,
            ci_low: AggregateNumber::Unavailable,
            ci_high: AggregateNumber::Unavailable,
            t_critical: AggregateNumber::Finite(t_critical),
            unit: unit.to_owned(),
        }));
    };
    let mean = AggregateNumber::Finite(moments.mean);
    let min = AggregateNumber::Finite(moments.min);
    let max = AggregateNumber::Finite(moments.max);
    if moments.n == 1 {
        return Ok(Some(ConfidenceMetric {
            mean,
            std: if single_run {
                AggregateNumber::Finite(0.0)
            } else {
                AggregateNumber::Unavailable
            },
            min,
            max,
            cv: if single_run {
                AggregateNumber::Finite(0.0)
            } else {
                AggregateNumber::Unavailable
            },
            se: if single_run {
                AggregateNumber::Finite(0.0)
            } else {
                AggregateNumber::Unavailable
            },
            ci_low: if single_run {
                mean
            } else {
                AggregateNumber::Unavailable
            },
            ci_high: if single_run {
                mean
            } else {
                AggregateNumber::Unavailable
            },
            t_critical: AggregateNumber::Unavailable,
            unit: unit.to_owned(),
        }));
    }
    let t_critical = student_t_critical(confidence_level, moments.n - 1)
        .map_err(|error| anyhow::anyhow!(error))?;
    let Some(standard_deviation) = moments.sample_std else {
        // The samples are finite but so extreme that their squared deviation
        // overflows. The mean and range stay truthful; every statistic derived
        // from the dispersion is unavailable for this one metric, never zero.
        return Ok(Some(ConfidenceMetric {
            mean,
            std: AggregateNumber::Unavailable,
            min,
            max,
            cv: AggregateNumber::Unavailable,
            se: AggregateNumber::Unavailable,
            ci_low: AggregateNumber::Unavailable,
            ci_high: AggregateNumber::Unavailable,
            t_critical: AggregateNumber::Finite(t_critical),
            unit: unit.to_owned(),
        }));
    };
    let standard_error = standard_deviation / (moments.n as f64).sqrt();
    let interval = t_critical * standard_error;
    let cv = if moments.mean == 0.0 {
        AggregateNumber::PositiveInfinity
    } else {
        AggregateNumber::Finite(standard_deviation / moments.mean)
    };
    Ok(Some(ConfidenceMetric {
        mean,
        std: AggregateNumber::Finite(standard_deviation),
        min,
        max,
        cv,
        se: AggregateNumber::Finite(standard_error),
        ci_low: AggregateNumber::Finite(moments.mean - interval),
        ci_high: AggregateNumber::Finite(moments.mean + interval),
        t_critical: AggregateNumber::Finite(t_critical),
        unit: unit.to_owned(),
    }))
}

/// Evaluate summary-stat convergence without performing filesystem or process IO.
///
/// Failed and cancelled trials are intentionally absent from `values`; they
/// still consume a scheduler trial, but never become statistical samples.
pub fn evaluate_convergence(
    spec: &ConvergenceSpec,
    results: &[ProfileRunResult],
) -> Result<ConvergenceDecision> {
    #[derive(Clone, Copy)]
    enum SummaryMode {
        Cv,
        CiWidth { confidence_level: f64 },
    }

    let (metric, stat, threshold, min_runs, mode) = match spec {
        ConvergenceSpec::CiWidth {
            metric,
            stat,
            threshold,
            confidence_level,
            min_runs,
        } => (
            metric,
            *stat,
            *threshold,
            *min_runs,
            SummaryMode::CiWidth {
                confidence_level: *confidence_level,
            },
        ),
        ConvergenceSpec::Cv {
            metric,
            stat,
            threshold,
            min_runs,
        } => (metric, *stat, *threshold, *min_runs, SummaryMode::Cv),
        ConvergenceSpec::Distribution {
            metric: _,
            threshold: _,
            min_runs: _,
        } => {
            return Ok(ConvergenceDecision {
                converged: false,
                usable_runs: 0,
                reason: ConvergenceReason::RecordSamplesUnavailable,
            });
        }
    };
    ensure!(
        threshold.is_finite() && (0.0..1.0).contains(&threshold),
        "convergence threshold must be finite and strictly between 0 and 1"
    );
    ensure!(min_runs >= 2, "convergence min_runs must be at least two");
    if let SummaryMode::CiWidth { confidence_level } = mode {
        ensure!(
            confidence_level.is_finite() && (0.0..1.0).contains(&confidence_level),
            "convergence confidence level must be finite and strictly between 0 and 1"
        );
    }
    let values = results
        .iter()
        .filter_map(|result| match &result.outcome {
            ProfileRunOutcome::Succeeded(summary) => summary
                .metrics
                .get(metric)
                .and_then(|observation| observation.stats.get(&stat))
                .copied()
                .filter(|value| value.is_finite()),
            ProfileRunOutcome::Failed { .. } | ProfileRunOutcome::Cancelled { .. } => None,
        })
        .collect::<Vec<_>>();
    if values.len() < min_runs as usize {
        return Ok(ConvergenceDecision {
            converged: false,
            usable_runs: values.len(),
            reason: if values.is_empty() {
                ConvergenceReason::MissingObservation
            } else {
                ConvergenceReason::InsufficientUsableRuns
            },
        });
    }
    // Extreme finite observations can overflow the mean or the dispersion. That
    // is an absent statistic, never a measured zero, so it cannot converge.
    let usable_runs = values.len();
    let Some((moments, standard_deviation)) = finite_sample_moments(values)
        .and_then(|moments| moments.sample_std.map(|std| (moments, std)))
    else {
        return Ok(ConvergenceDecision {
            converged: false,
            usable_runs,
            reason: ConvergenceReason::StatisticUnavailable,
        });
    };
    if moments.mean == 0.0 {
        return Ok(ConvergenceDecision {
            converged: false,
            usable_runs: moments.n,
            reason: ConvergenceReason::ZeroMean,
        });
    }
    let relative = match mode {
        SummaryMode::Cv => standard_deviation / moments.mean.abs(),
        SummaryMode::CiWidth { confidence_level } => {
            let critical = student_t_critical(confidence_level, moments.n - 1)
                .map_err(|error| anyhow::anyhow!(error))?;
            (2.0 * critical * standard_deviation / (moments.n as f64).sqrt()) / moments.mean.abs()
        }
    };
    let converged = relative < threshold;
    Ok(ConvergenceDecision {
        converged,
        usable_runs: moments.n,
        reason: if converged {
            ConvergenceReason::ThresholdMet
        } else {
            ConvergenceReason::ThresholdNotMet
        },
    })
}

/// Evaluate a distribution criterion from bounded profiling-record samples.
///
/// `successful_trial_samples` is in scheduler execution order. Every entry
/// belongs to a successful trial; an absent or corrupt records artifact is
/// represented by an empty vector and prevents early convergence rather than
/// becoming a scheduler error. Non-finite peer observations are omitted before
/// counting usable runs and constructing either distribution.
pub fn evaluate_distribution_convergence(
    threshold: f64,
    min_runs: u32,
    successful_trial_samples: &[Vec<f64>],
) -> Result<ConvergenceDecision> {
    ensure!(
        threshold.is_finite() && (0.0..1.0).contains(&threshold),
        "distribution convergence threshold must be finite and strictly between 0 and 1"
    );
    ensure!(min_runs >= 2, "convergence min_runs must be at least two");
    let usable_runs = successful_trial_samples
        .iter()
        .filter(|samples| samples.iter().any(|value| value.is_finite()))
        .count();
    if usable_runs < min_runs as usize {
        return Ok(ConvergenceDecision {
            converged: false,
            usable_runs,
            reason: ConvergenceReason::InsufficientUsableRuns,
        });
    }
    let Some(latest) = successful_trial_samples
        .last()
        .map(|samples| {
            samples
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>()
        })
        .filter(|samples| !samples.is_empty())
    else {
        return Ok(ConvergenceDecision {
            converged: false,
            usable_runs,
            reason: ConvergenceReason::RecordSamplesUnavailable,
        });
    };
    let prior = successful_trial_samples[..successful_trial_samples.len() - 1]
        .iter()
        .flatten()
        .copied()
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    let Some(p_value) =
        two_sample_ks_p_value(&prior, &latest).map_err(|error| anyhow::anyhow!(error))?
    else {
        return Ok(ConvergenceDecision {
            converged: false,
            usable_runs,
            reason: ConvergenceReason::InsufficientDistributionSamples,
        });
    };
    let converged = p_value > threshold;
    Ok(ConvergenceDecision {
        converged,
        usable_runs,
        reason: if converged {
            ConvergenceReason::ThresholdMet
        } else {
            ConvergenceReason::ThresholdNotMet
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;

    #[test]
    fn distribution_convergence_filters_nonfinite_values_before_admission() {
        let clean = vec![vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]];
        let dirty = vec![
            vec![f64::NAN, 1.0, 2.0, 3.0],
            vec![1.0, 2.0, f64::INFINITY, 3.0],
        ];
        let expected = evaluate_distribution_convergence(0.05, 2, &clean).expect("finite samples");
        let actual = evaluate_distribution_convergence(0.05, 2, &dirty).expect("filtered samples");
        assert!(actual.converged);
        assert_eq!(actual.usable_runs, expected.usable_runs);
        assert_eq!(actual.reason, expected.reason);
        let absent = evaluate_distribution_convergence(
            0.05,
            2,
            &[vec![1.0, 2.0], vec![f64::NAN, f64::NEG_INFINITY]],
        )
        .expect("no finite latest samples");
        assert!(!absent.converged);
        assert_eq!(absent.usable_runs, 1);
        let unavailable = evaluate_distribution_convergence(
            0.05,
            2,
            &[vec![1.0, 2.0], vec![1.0, 2.0], vec![f64::NAN]],
        )
        .expect("missing latest distribution");
        assert!(!unavailable.converged);
        assert_eq!(
            unavailable.reason,
            ConvergenceReason::RecordSamplesUnavailable
        );
    }

    /// One successful observation carrying an accuracy rollup row in the shape
    /// `summary_observation` produces for it: the numerator as `sum` and the
    /// evaluated population as `count`, with no ratio value.
    fn accuracy_summary(correct: f64) -> RunSummaryObservation {
        RunSummaryObservation {
            metrics: BTreeMap::from([(
                "accuracy.overall".to_owned(),
                SummaryMetricObservation {
                    unit: "ratio".to_owned(),
                    stats: BTreeMap::from([(SummaryStat::Sum, correct), (SummaryStat::Count, 4.0)]),
                },
            )]),
            submission: None,
            dataset_provenance: None,
        }
    }

    #[test]
    fn aggregation_admission_matches_the_terminal_outcome_matrix() {
        for (successful, failed, expected) in [
            (0, 1, false),
            (0, 2, false),
            (1, 0, true),
            (1, 1, false),
            (2, 0, true),
            (2, 1, true),
        ] {
            assert_eq!(
                should_aggregate_runs(successful, failed),
                expected,
                "successful={successful}, failed={failed}"
            );
        }
    }

    /// `aggregate_confidence` adopts every observed stat except `count`,
    /// mirroring the oracle's `local_executor` (which adopts every exported
    /// metric dict carrying a `unit` key) and `aggregation/confidence.py`
    /// (which aggregates every `STAT_KEYS` stat). The accuracy rows therefore
    /// reach the sweep aggregate exactly as the oracle's do.
    #[test]
    fn confidence_aggregate_carries_accuracy_rows() {
        let results = vec![
            ProfileRunResult::succeeded(0, "t0", PathBuf::from("/tmp/t0"), accuracy_summary(1.0)),
            ProfileRunResult::succeeded(1, "t1", PathBuf::from("/tmp/t1"), accuracy_summary(3.0)),
        ];

        let aggregate = aggregate_confidence(&results, 0.95, 0.0).expect("aggregate observations");

        let metric = aggregate
            .metrics
            .get("accuracy.overall_sum")
            .expect("the accuracy row is aggregated across trials");
        assert_eq!(metric.unit, "ratio");
        assert_eq!(metric.mean, AggregateNumber::Finite(2.0));
        assert_eq!(metric.min, AggregateNumber::Finite(1.0));
        assert_eq!(metric.max, AggregateNumber::Finite(3.0));
        // The graded count is a per-run cardinality, not a cross-trial
        // statistic, so it is the one stat the aggregate drops.
        assert!(!aggregate.metrics.contains_key("accuracy.overall_count"));
    }
}
