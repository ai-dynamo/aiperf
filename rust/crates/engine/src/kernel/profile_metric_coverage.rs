// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Post-run scenario coverage measured from actual profiling phase starts.

use aiperf_core::model::metrics::window::ProfileMetricDurationCoverage;
#[cfg(test)]
use aiperf_core::model::metrics::{Phase as MetricsPhase, RecordIngest};
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
#[cfg(test)]
use aiperf_results::metrics::MetricsAccumulator;

/// The lowered phase program the coverage gate reads, projected from a plan.
///
/// A single-process run evaluates its own plan directly. A distributed
/// controller never holds the worker groups' plans, so the controller's
/// admitted lowerer captures this projection and judges the merged tally
/// against it: the same execution-ordered phases and authored-origin map a
/// worker group executes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileMetricCoveragePlan {
    phases: Vec<CoveragePhase>,
    authored_phase_indices: Vec<Option<usize>>,
}

/// One execution-ordered phase's coverage inputs.
#[derive(Clone, Debug)]
struct CoveragePhase {
    name: String,
    is_warmup: bool,
    /// Configured duration in seconds; `None` for a count-bounded phase.
    duration: Option<f64>,
}

// Durations are validated configuration values; bit equality keeps the
// projection `Eq` so the corpus facts that carry it can stay `Eq`.
impl PartialEq for CoveragePhase {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.is_warmup == other.is_warmup
            && self.duration.map(f64::to_bits) == other.duration.map(f64::to_bits)
    }
}

impl Eq for CoveragePhase {}

impl ProfileMetricCoveragePlan {
    /// Project the execution-ordered `phases` and their authored-origin map.
    ///
    /// The map is retained verbatim, unvalidated: [`Self::evaluate`] reports a
    /// malformed map as a validation error rather than this projection
    /// silently repairing it.
    pub fn new(phases: &[PhaseSpec], authored_phase_indices: &[Option<usize>]) -> Self {
        Self {
            phases: phases
                .iter()
                .map(|phase| {
                    let common = phase.common();
                    CoveragePhase {
                        name: common.name.clone(),
                        is_warmup: common.is_warmup(),
                        duration: common.duration,
                    }
                })
                .collect(),
            authored_phase_indices: authored_phase_indices.to_vec(),
        }
    }

    /// Project a lowering that executes exactly the authored phase sequence.
    pub fn authored(phases: &[PhaseSpec]) -> Self {
        let identity: Vec<Option<usize>> = (0..phases.len()).map(Some).collect();
        Self::new(phases, &identity)
    }

    /// Number of execution-ordered phases, the length `phase_starts` indexes.
    pub fn phase_count(&self) -> usize {
        self.phases.len()
    }

    /// Validates eligible phases after records have drained, without preventing exports.
    /// Lifecycle starts follow execution order; metric rows use authored phase origins.
    pub fn evaluate(
        &self,
        accumulator: &aiperf_results::metrics::MetricsAccumulator,
        scenario_name: Option<&str>,
        phase_starts: &[Option<i64>],
        was_cancelled: bool,
    ) -> (Vec<ProfileMetricDurationCoverage>, Vec<ReportError>) {
        let mut coverage = Vec::new();
        let mut errors = Vec::new();
        if was_cancelled {
            return (coverage, errors);
        }
        let Some(spec) = scenario_name.and_then(aiperf_workloads::agentx::scenario::get_scenario)
        else {
            return (coverage, errors);
        };
        let Some(required_ratio) = spec.minimum_profile_metric_coverage_ratio else {
            return (coverage, errors);
        };
        let mut authored_indices = std::collections::HashSet::new();
        if self.phases.len() != self.authored_phase_indices.len()
            || self
                .authored_phase_indices
                .iter()
                .flatten()
                .any(|index| !authored_indices.insert(*index))
        {
            errors.push(ReportError {
                projection_parts: Vec::new(),
                code: None,
                error_type: "ProfileMetricCoverageValidationError".to_owned(),
                message: aiperf_core::model::exchange::redact::redact_diagnostic("Profiling metric coverage could not be validated because the phase origin map has an invalid length or duplicate authored indices."),
                cause: None,
                cause_chain: None,
                count: 1,
            });
            return (coverage, errors);
        }
        for (phase_index, phase) in self.phases.iter().enumerate() {
            if phase.is_warmup {
                continue;
            }
            let Some(duration) = phase.duration else {
                continue;
            };
            if duration < spec.min_benchmark_duration_seconds as f64 {
                tracing::info!(phase = %phase.name, duration, minimum = spec.min_benchmark_duration_seconds,
                    "skipping profiling metric coverage validation: configured duration below scenario minimum");
                continue;
            }
            let Some(authored_phase_index) = self.authored_phase_indices[phase_index] else {
                errors.push(ReportError {
                    projection_parts: Vec::new(),
                    code: None,
                    error_type: "ProfileMetricCoverageValidationError".to_owned(),
                    message: aiperf_core::model::exchange::redact::redact_diagnostic(format!("Profiling metric coverage could not be validated for phase '{}' because its authored origin is unavailable.", phase.name)),
                    cause: None,
                    cause_chain: None,
                    count: 1,
                });
                continue;
            };
            let Some(start_ns) = phase_starts.get(phase_index).copied().flatten() else {
                errors.push(ReportError {
                    projection_parts: Vec::new(),
                    code: None,
                    error_type: "ProfileMetricCoverageValidationError".to_owned(),
                    message: aiperf_core::model::exchange::redact::redact_diagnostic(format!("Profiling metric coverage could not be validated for phase '{}' because its start time is unavailable.", phase.name)),
                    cause: None,
                    cause_chain: None,
                    count: 1,
                });
                continue;
            };
            let ctx = aiperf_core::model::metrics::window::ExportContext {
                start_ns: Some(start_ns),
                end_ns: None,
                phase: Some(aiperf_core::model::metrics::window::Phase::Profiling),
                phase_index: Some(authored_phase_index),
            };
            if let Some(mut result) =
                accumulator.profile_metric_duration_coverage(&ctx, duration, required_ratio)
            {
                result.phase_name = phase.name.clone();
                coverage.push(result);
            }
        }
        (coverage, errors)
    }
}

/// Validates eligible phases after records have drained, without preventing exports.
/// Lifecycle starts follow execution order; metric rows use authored phase origins.
pub fn evaluate_profile_metric_coverage(
    accumulator: &aiperf_results::metrics::MetricsAccumulator,
    scenario_name: Option<&str>,
    phases: &[PhaseSpec],
    authored_phase_indices: &[Option<usize>],
    phase_starts: &[Option<i64>],
    was_cancelled: bool,
) -> (Vec<ProfileMetricDurationCoverage>, Vec<ReportError>) {
    ProfileMetricCoveragePlan::new(phases, authored_phase_indices).evaluate(
        accumulator,
        scenario_name,
        phase_starts,
        was_cancelled,
    )
}

/// One failure message per phase whose computed coverage did not pass, or
/// `None` when every phase passed (including when no scenario check applied).
///
/// The terminal outcome of this gate is `insufficient_profile_metric_coverage`
/// ([`aiperf_core::model::report::report_view::INSUFFICIENT_PROFILE_METRIC_COVERAGE`])
/// for the single-process coordinator and the distributed controller alike.
/// Mirrors the Python engine's `_validate_profile_metric_duration_coverage`
/// fatal-error path.
pub fn profile_metric_coverage_failures(
    coverage: &[ProfileMetricDurationCoverage],
) -> Option<Vec<String>> {
    let failed: Vec<String> = coverage
        .iter()
        .filter(|coverage| !coverage.passed())
        .map(|coverage| {
            format!(
                "Profiling metric coverage below the required {:.1}% for phase '{}': TTFT={:.1}%, inter-token latency={:.1}% over the configured {:.1}s duration. Neither latency signal extended into the final {:.1}s before the nominal profiling end; check inference server logs for a stalled or unavailable server.",
                coverage.required_ratio * 100.0,
                coverage.phase_name,
                coverage.ttft_ratio * 100.0,
                coverage.inter_token_latency_ratio * 100.0,
                coverage.expected_duration_seconds,
                coverage.expected_duration_seconds * (1.0 - coverage.required_ratio),
            )
        })
        .collect();
    (!failed.is_empty()).then_some(failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phase(name: &str, duration: Option<f64>) -> PhaseSpec {
        serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": name, "exclude_from_results": false,
            "concurrency": 1, "duration": duration,
        }))
        .unwrap()
    }

    fn record(start: i64, ttft: i64, phase_index: usize) -> RecordIngest {
        let mut ingest = RecordIngest::minimal(start, ttft, MetricsPhase::Profiling);
        ingest.first_token_ns = Some(ttft);
        ingest.first_output_token_ns = Some(ttft);
        ingest.tokens.input = Some(10);
        ingest.tokens.output = Some(1);
        ingest.phase_index = Some(phase_index);
        ingest
    }

    #[test]
    fn authored_plan_is_the_identity_origin_map_and_compares_by_value() {
        let phases = [phase("first", Some(900.0)), phase("second", None)];
        let plan = ProfileMetricCoveragePlan::authored(&phases);
        assert_eq!(
            plan,
            ProfileMetricCoveragePlan::new(&phases, &[Some(0), Some(1)])
        );
        assert_eq!(plan.phase_count(), 2);
        assert_ne!(
            plan,
            ProfileMetricCoveragePlan::new(
                &[phase("first", Some(901.0)), phase("second", None)],
                &[Some(0), Some(1)]
            )
        );
        assert_ne!(
            plan,
            ProfileMetricCoveragePlan::new(&phases, &[None, Some(0)])
        );
        assert_eq!(ProfileMetricCoveragePlan::default().phase_count(), 0);
    }

    #[test]
    fn failures_name_only_the_phases_below_the_ratio() {
        let coverage = |phase_name: &str, ttft_ratio: f64| ProfileMetricDurationCoverage {
            phase_name: phase_name.to_owned(),
            expected_duration_seconds: 900.0,
            required_ratio: 0.95,
            ttft_ratio,
            inter_token_latency_ratio: 0.0,
        };
        assert_eq!(profile_metric_coverage_failures(&[]), None);
        assert_eq!(
            profile_metric_coverage_failures(&[coverage("ok", 0.96)]),
            None
        );
        let failures =
            profile_metric_coverage_failures(&[coverage("ok", 0.96), coverage("short", 0.5)])
                .unwrap();
        assert_eq!(failures.len(), 1);
        assert!(failures[0].starts_with(
            "Profiling metric coverage below the required 95.0% for phase 'short': TTFT=50.0%"
        ));
    }

    #[test]
    fn late_first_request_does_not_move_phase_start() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record(120_000_000_000, 1_700_000_000_000, 0));
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &accumulator,
            Some("inferencex-agentx-mvp"),
            &[phase("profiling", Some(1800.0))],
            &[Some(0)],
            &[Some(0)],
            false,
        );
        assert!(errors.is_empty());
        assert_eq!(coverage[0].phase_name, "profiling");
        assert!((coverage[0].ttft_ratio - 1700.0 / 1800.0).abs() < 1e-12);
        assert!(!coverage[0].passed());
    }

    #[test]
    fn cancellation_skips_even_missing_start() {
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &MetricsAccumulator::new(),
            Some("inferencex-agentx-mvp"),
            &[phase("profiling", Some(1800.0))],
            &[Some(0)],
            &[],
            true,
        );
        assert!(coverage.is_empty());
        assert!(errors.is_empty());
    }

    #[test]
    fn missing_start_is_fatal_validation_error() {
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &MetricsAccumulator::new(),
            Some("inferencex-agentx-mvp"),
            &[phase("profiling", Some(1800.0))],
            &[Some(0)],
            &[None],
            false,
        );
        assert!(coverage.is_empty());
        assert_eq!(errors[0].error_type, "ProfileMetricCoverageValidationError");
        assert_eq!(
            errors[0].message,
            "Profiling metric coverage could not be validated for phase 'profiling' because its start time is unavailable."
        );
    }

    #[test]
    fn second_phase_uses_actual_start_not_nominal_duration_sum() {
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record(2_100_000_000_000, 3_830_000_000_000, 1));
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &accumulator,
            Some("inferencex-agentx-mvp"),
            &[phase("first", Some(1800.0)), phase("second", Some(1800.0))],
            &[Some(0), Some(1)],
            &[Some(0), Some(2_100_000_000_000)],
            false,
        );
        assert!(errors.is_empty());
        assert!(!coverage[0].passed());
        assert!((coverage[1].ttft_ratio - 1730.0 / 1800.0).abs() < 1e-12);
        assert!(coverage[1].passed());
    }

    #[test]
    fn synthetic_warmup_uses_authored_rows_and_actual_profiling_start() {
        for (signal_seconds, expected_ratio, passed) in [(964, 0.96, true), (550, 0.50, false)] {
            let mut accumulator = MetricsAccumulator::new();
            accumulator.process_record(&record(
                (signal_seconds - 1) * 1_000_000_000,
                signal_seconds * 1_000_000_000,
                0,
            ));
            let (coverage, errors) = evaluate_profile_metric_coverage(
                &accumulator,
                Some("inferencex-agentx-mvp"),
                &[phase("warmup", None), phase("profiling", Some(900.0))],
                &[None, Some(0)],
                &[Some(0), Some(100_000_000_000)],
                false,
            );
            assert!(errors.is_empty());
            assert_eq!(coverage.len(), 1);
            assert_eq!(coverage[0].phase_name, "profiling");
            assert!((coverage[0].ttft_ratio - expected_ratio).abs() < 1e-12);
            assert_eq!(coverage[0].passed(), passed);
        }
    }

    #[test]
    fn authored_holes_and_later_phases_keep_distinct_signal_populations() {
        for (origins, first_signal, expected_first) in [
            ([None, Some(1), Some(2)], Some(964), 0.96),
            ([None, Some(0), Some(1)], Some(550), 0.50),
            ([None, Some(0), Some(1)], None, 0.0),
        ] {
            let mut accumulator = MetricsAccumulator::new();
            if let Some(signal) = first_signal {
                accumulator.process_record(&record(
                    (signal - 1) * 1_000_000_000,
                    signal * 1_000_000_000,
                    origins[1].unwrap(),
                ));
            }
            accumulator.process_record(&record(
                2_863_000_000_000,
                2_864_000_000_000,
                origins[2].unwrap(),
            ));
            let (coverage, errors) = evaluate_profile_metric_coverage(
                &accumulator,
                Some("inferencex-agentx-mvp"),
                &[
                    phase("warmup", None),
                    phase("first", Some(900.0)),
                    phase("second", Some(900.0)),
                ],
                &origins,
                &[Some(0), Some(100_000_000_000), Some(2_000_000_000_000)],
                false,
            );
            assert!(errors.is_empty());
            assert_eq!(coverage.len(), 2);
            assert_eq!(coverage[0].phase_name, "first");
            assert_eq!(coverage[1].phase_name, "second");
            assert!((coverage[0].ttft_ratio - expected_first).abs() < 1e-12);
            assert_eq!(coverage[0].passed(), expected_first >= 0.95);
            assert!((coverage[1].ttft_ratio - 0.96).abs() < 1e-12);
            assert!(coverage[1].passed());
        }
    }

    #[test]
    fn malformed_origin_maps_fail_without_broadening_metric_selection() {
        let phases = [phase("first", Some(900.0)), phase("second", Some(900.0))];
        for origins in [
            vec![Some(0)],
            vec![Some(0), Some(1), Some(2)],
            vec![Some(0), Some(0)],
            vec![None, None],
        ] {
            let (coverage, errors) = evaluate_profile_metric_coverage(
                &MetricsAccumulator::new(),
                Some("inferencex-agentx-mvp"),
                &phases,
                &origins,
                &[Some(0), Some(1_000_000_000_000)],
                false,
            );
            assert!(coverage.is_empty());
            assert!(!errors.is_empty());
            assert!(
                errors
                    .iter()
                    .all(|error| error.error_type == "ProfileMetricCoverageValidationError")
            );
        }
    }

    #[test]
    fn below_minimum_duration_still_skips_missing_start() {
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &MetricsAccumulator::new(),
            Some("inferencex-agentx-mvp"),
            &[phase("profiling", Some(899.0))],
            &[Some(0)],
            &[None],
            false,
        );
        assert!(coverage.is_empty());
        assert!(errors.is_empty());
    }

    #[test]
    fn skips_ineligible_phases_and_scenarios() {
        for scenario in [
            None,
            Some("not-a-real-scenario"),
            Some("recorded-agent-default"),
            Some("inferencex-agentx-mvp"),
        ] {
            let (coverage, errors) = evaluate_profile_metric_coverage(
                &MetricsAccumulator::new(),
                scenario,
                &[
                    phase("warmup", Some(1800.0)),
                    phase("short", Some(60.0)),
                    phase("count", None),
                ],
                &[Some(0), Some(1), Some(2)],
                &[],
                false,
            );
            assert!(coverage.is_empty());
            assert!(errors.is_empty());
        }
    }
}
