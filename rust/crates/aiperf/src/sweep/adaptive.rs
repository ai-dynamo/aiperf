// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive-search observation extraction shared by the local profile host and
//! the Kubernetes sweep controller: the summary-artifact name rule, per-trial
//! objective and constraint reads, cell pooling, and the multi-tier planner
//! warning.

use std::collections::BTreeMap;
use std::path::Path;

use aiperf_core::config::model::artifacts::Artifacts;
use aiperf_core::planner_protocol::{
    Constraint, ConstraintOperator, ObservationSchema, ObservationStat, observation_stat_name,
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::sweep::artifacts::PinnedArtifactRoot;

/// Warn when the declared tier count makes the authored planner inert for
/// algorithm selection.
///
/// The oracle logs the same warning from `build_search_planner` whenever two or
/// more `sla_tiers` are declared and the authored planner is not
/// `smooth_isotonic`.
/// The shared precision and warmup settings still apply during native proposal
/// materialization; the warning concerns the authored planner's other,
/// algorithm-specific knobs.
///
/// Call this from the site that *starts* a search, once per run — never from
/// descriptor resolution. The Kubernetes controller resolves a descriptor on
/// every reconcile and again for every child materialization, so a warning tied
/// to resolution would repeat once per `(iteration, trial)`.
pub fn warn_adaptive_tier_override(planner: &str, tiers: usize) {
    if tiers >= 2 && planner != "smooth_isotonic" {
        tracing::warn!(
            planner = %planner,
            tiers = tiers,
            "adaptive_search: the authored planner is not used when two or more slaTiers are declared; \
             the multi-tier planner runs its own bracket/bisection method and the authored planner's \
             own knobs are not consulted"
        );
    }
}

/// Read planner observations only from the finalized native summary artifact.
/// Python never participates in objective extraction or trial classification.
pub type AdaptiveObservationValues = (BTreeMap<String, f64>, BTreeMap<String, Option<f64>>);

/// One adaptive cell trial's observation with per-field leniency: each schema
/// objective and constraint resolves independently, so a trial missing one
/// metric still contributes its remaining finite values. This mirrors the
/// oracle's per-trial field filtering, which skips failed trials, missing
/// metrics or statistics, and non-finite values per field.
pub struct AdaptiveTrialObservation {
    objectives: BTreeMap<String, f64>,
    constraint_violations: BTreeMap<String, Option<f64>>,
}

/// Read one adaptive cell trial's observation from its finalized native
/// summary artifact. Python never participates in objective extraction or
/// trial classification.
pub fn read_adaptive_trial_observation(
    summary_name: &str,
    artifacts: &PinnedArtifactRoot,
    artifact_relative: &Path,
    artifact_dir: &std::path::Path,
    schema: &ObservationSchema,
) -> Result<AdaptiveTrialObservation> {
    const MAX_ADAPTIVE_SUMMARY_BYTES: usize = 64 * 1024 * 1024;
    let relative = artifact_relative.join(summary_name);
    let bytes = artifacts
        .read_bounded(&relative, MAX_ADAPTIVE_SUMMARY_BYTES)
        .with_context(|| {
            format!(
                "read bounded native adaptive summary {}",
                artifact_dir.join(summary_name).display()
            )
        })?;
    let summary: Value =
        serde_json::from_slice(&bytes).context("decode native adaptive summary")?;
    Ok(adaptive_trial_observation_from_summary(&summary, schema))
}

/// The summary filename an adaptive trial writes.
///
/// Under an authored `artifacts.prefix` the exporter names it `<stem>.json`;
/// with no stem it is `profile_export_aiperf.json`. Resolving
/// it through the typed policy (`Artifacts::secondary_export_name`) keeps the
/// reader on the exporter's own naming rule, so a prefixed adaptive sweep
/// resolves each trial's summary instead of excluding every trial from
/// convergence.
///
/// Shared with the in-cluster controller's twin reader
/// (`adaptive_child_summary_name`), so the local planner and
/// the operator resolve the same name from the same rule.
pub fn adaptive_summary_name(artifacts: Option<&Artifacts>) -> String {
    const DEFAULT_SUMMARY_JSON: &str = "profile_export_aiperf.json";
    artifacts.map_or_else(
        || DEFAULT_SUMMARY_JSON.to_owned(),
        |artifacts| artifacts.secondary_export_name(DEFAULT_SUMMARY_JSON, ".json"),
    )
}

fn adaptive_trial_observation_from_summary(
    summary: &Value,
    schema: &ObservationSchema,
) -> AdaptiveTrialObservation {
    let objectives = schema
        .objectives
        .iter()
        .filter_map(|objective| {
            finite_summary_stat(summary, &objective.metric, &objective.stat)
                .map(|value| (objective.name.clone(), value))
        })
        .collect();
    let constraint_violations = schema
        .constraints
        .iter()
        .map(|constraint| {
            let violation = finite_summary_stat(summary, &constraint.metric, &constraint.stat)
                .map(|observed| constraint_violation(constraint, observed));
            (constraint.key.clone(), violation)
        })
        .collect();
    AdaptiveTrialObservation {
        objectives,
        constraint_violations,
    }
}

fn finite_summary_stat(summary: &Value, metric: &str, stat: &ObservationStat) -> Option<f64> {
    summary
        .get(metric)
        .and_then(|metric| metric.get(observation_stat_name(stat)))
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
}

fn constraint_violation(constraint: &Constraint, observed: f64) -> f64 {
    match constraint.operator {
        ConstraintOperator::Lt | ConstraintOperator::Le => observed - constraint.threshold,
        ConstraintOperator::Gt | ConstraintOperator::Ge => constraint.threshold - observed,
        ConstraintOperator::Eq => (observed - constraint.threshold).abs(),
    }
}

/// Pool one adaptive cell's per-trial observations into the single terminal
/// tell the helper expects, matching the oracle's objective extraction: each
/// objective averages its finite per-trial values, except that a percentile
/// objective under `pooled` pooling uses the percentile of per-request samples
/// pooled across trials (falling back to the mean when no samples were
/// readable). Any objective with no finite value across the cell fails the
/// whole observation, which the caller reports as a failed trial.
pub fn pool_adaptive_cell_observations(
    schema: &ObservationSchema,
    pooling: &str,
    trials: &[AdaptiveTrialObservation],
    pooled_samples: &BTreeMap<String, Vec<f64>>,
) -> Option<AdaptiveObservationValues> {
    let mut objectives = BTreeMap::new();
    for objective in &schema.objectives {
        let pooled_value = if pooling == "pooled" {
            observation_percentile(&objective.stat).and_then(|fraction| {
                pooled_samples
                    .get(&objective.name)
                    .and_then(|samples| pooled_percentile(samples.clone(), fraction).ok())
            })
        } else {
            None
        };
        let value = match pooled_value {
            Some(value) => value,
            None => {
                let mut sum = 0.0;
                let mut count = 0_usize;
                for trial in trials {
                    if let Some(value) = trial.objectives.get(&objective.name) {
                        sum += value;
                        count += 1;
                    }
                }
                if count == 0 {
                    return None;
                }
                sum / count as f64
            }
        };
        objectives.insert(objective.name.clone(), value);
    }
    let constraints = schema
        .constraints
        .iter()
        .map(|constraint| {
            let mut sum = 0.0;
            let mut count = 0_usize;
            for trial in trials {
                if let Some(Some(violation)) = trial.constraint_violations.get(&constraint.key) {
                    sum += violation;
                    count += 1;
                }
            }
            (
                constraint.key.clone(),
                (count > 0).then_some(sum / count as f64),
            )
        })
        .collect();
    Some((objectives, constraints))
}

/// The cell's per-trial normalized constraint maps, one per trial that
/// produced a readable observation, in execution order.
///
/// The pooled mean from [`pool_adaptive_cell_observations`] feeds the sampler
/// and the planner margins; this is the evidence for the oracle's
/// any-successful-trial SLA verdict (`iteration_feasibility`), which a mean of
/// signed violations cannot reproduce. Every map names every schema constraint
/// (`None` for an unmeasured one), the exact shape the planner wire validates.
pub fn adaptive_cell_trial_violations(
    trials: &[AdaptiveTrialObservation],
) -> Vec<BTreeMap<String, Option<f64>>> {
    trials
        .iter()
        .map(|trial| trial.constraint_violations.clone())
        .collect()
}

pub fn observation_percentile(stat: &ObservationStat) -> Option<f64> {
    Some(match stat {
        ObservationStat::P1 => 0.01,
        ObservationStat::P5 => 0.05,
        ObservationStat::P10 => 0.10,
        ObservationStat::P25 => 0.25,
        ObservationStat::P50 => 0.50,
        ObservationStat::P75 => 0.75,
        ObservationStat::P90 => 0.90,
        ObservationStat::P95 => 0.95,
        ObservationStat::P99 => 0.99,
        ObservationStat::Avg | ObservationStat::Min | ObservationStat::Max => return None,
    })
}

fn pooled_percentile(mut samples: Vec<f64>, fraction: f64) -> Result<f64> {
    ensure!(
        !samples.is_empty(),
        "pooled adaptive percentile has no finite samples"
    );
    samples.sort_by(f64::total_cmp);
    let rank = fraction * (samples.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let weight = rank - lower as f64;
    Ok(samples[lower] + (samples[upper] - samples[lower]) * weight)
}

/// Decode finite planner observations from one finalized native summary.
/// Kubernetes reads the same artifact through its result sidecar, while local
/// profile supplies bytes from its artifact directory.
pub fn adaptive_observations_from_summary(
    bytes: &[u8],
    schema: &ObservationSchema,
) -> Result<AdaptiveObservationValues> {
    let summary: Value = serde_json::from_slice(bytes).context("decode native adaptive summary")?;
    let objectives = schema
        .objectives
        .iter()
        .map(|objective| {
            let stat = observation_stat_name(&objective.stat);
            let value = finite_summary_stat(&summary, &objective.metric, &objective.stat)
                .with_context(|| {
                    format!(
                        "native adaptive summary lacks finite {}.{stat}",
                        objective.metric
                    )
                })?;
            Ok((objective.name.clone(), value))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let constraints = schema
        .constraints
        .iter()
        .map(|constraint| {
            let violation = finite_summary_stat(&summary, &constraint.metric, &constraint.stat)
                .map(|observed| constraint_violation(constraint, observed));
            (constraint.key.clone(), violation)
        })
        .collect();
    Ok((objectives, constraints))
}

#[cfg(test)]
mod tests {
    use aiperf_core::planner_protocol::{Objective, ObjectiveDirection};
    use serde_json::json;

    use super::*;

    fn adaptive_cell_test_schema() -> ObservationSchema {
        ObservationSchema {
            objectives: vec![
                Objective {
                    name: "output_token_throughput:avg".to_owned(),
                    metric: "output_token_throughput".to_owned(),
                    stat: ObservationStat::Avg,
                    direction: ObjectiveDirection::Maximize,
                    threshold: None,
                },
                Objective {
                    name: "time_to_first_token:p95".to_owned(),
                    metric: "time_to_first_token".to_owned(),
                    stat: ObservationStat::P95,
                    direction: ObjectiveDirection::Minimize,
                    threshold: None,
                },
            ],
            constraints: vec![Constraint {
                key: "sla:time_to_first_token:p95:lt:200".to_owned(),
                metric: "time_to_first_token".to_owned(),
                stat: ObservationStat::P95,
                operator: ConstraintOperator::Lt,
                threshold: 200.0,
                tier: None,
            }],
        }
    }

    fn adaptive_trial(
        objectives: &[(&str, f64)],
        violations: &[(&str, Option<f64>)],
    ) -> AdaptiveTrialObservation {
        AdaptiveTrialObservation {
            objectives: objectives
                .iter()
                .map(|(key, value)| (key.to_string(), *value))
                .collect(),
            constraint_violations: violations
                .iter()
                .map(|(key, value)| (key.to_string(), *value))
                .collect(),
        }
    }

    #[test]
    fn pool_adaptive_cell_observations_averages_finite_values_across_trials() {
        let schema = adaptive_cell_test_schema();
        let trials = vec![
            adaptive_trial(
                &[
                    ("output_token_throughput:avg", 40.0),
                    ("time_to_first_token:p95", 180.0),
                ],
                &[("sla:time_to_first_token:p95:lt:200", Some(20.0))],
            ),
            // A trial missing one objective still contributes its other values.
            adaptive_trial(&[("output_token_throughput:avg", 50.0)], &[]),
            adaptive_trial(
                &[
                    ("output_token_throughput:avg", 42.0),
                    ("time_to_first_token:p95", 190.0),
                ],
                &[("sla:time_to_first_token:p95:lt:200", Some(10.0))],
            ),
        ];
        let (objectives, constraints) =
            pool_adaptive_cell_observations(&schema, "mean", &trials, &BTreeMap::new())
                .expect("all objectives resolve");
        assert_eq!(objectives["output_token_throughput:avg"], 44.0);
        assert_eq!(objectives["time_to_first_token:p95"], 185.0);
        assert_eq!(
            constraints["sla:time_to_first_token:p95:lt:200"],
            Some(15.0)
        );
    }

    #[test]
    fn pool_adaptive_cell_observations_fails_when_any_objective_has_no_values() {
        let schema = adaptive_cell_test_schema();
        let trials = vec![adaptive_trial(
            &[("output_token_throughput:avg", 40.0)],
            &[],
        )];
        assert!(
            pool_adaptive_cell_observations(&schema, "mean", &trials, &BTreeMap::new()).is_none()
        );
        // A cell with no successful trials at all also fails.
        assert!(pool_adaptive_cell_observations(&schema, "mean", &[], &BTreeMap::new()).is_none());
    }

    #[test]
    fn pool_adaptive_cell_observations_pools_percentile_samples_across_trials() {
        let schema = adaptive_cell_test_schema();
        let trials = vec![
            adaptive_trial(
                &[
                    ("output_token_throughput:avg", 40.0),
                    ("time_to_first_token:p95", 999.0),
                ],
                &[],
            ),
            adaptive_trial(
                &[
                    ("output_token_throughput:avg", 50.0),
                    ("time_to_first_token:p95", 1.0),
                ],
                &[],
            ),
        ];
        let pooled_samples = BTreeMap::from([(
            "time_to_first_token:p95".to_owned(),
            vec![10.0, 20.0, 30.0, 40.0],
        )]);
        let (objectives, _) =
            pool_adaptive_cell_observations(&schema, "pooled", &trials, &pooled_samples)
                .expect("all objectives resolve");
        // The percentile objective ignores per-trial summary stats and uses
        // the samples pooled across trials (p95 of 10..=40 by linear
        // interpolation); the avg objective still averages per-trial values.
        assert_eq!(objectives["time_to_first_token:p95"], 38.5);
        assert_eq!(objectives["output_token_throughput:avg"], 45.0);

        // With no readable samples the pooled objective falls back to the mean.
        let (objectives, _) =
            pool_adaptive_cell_observations(&schema, "pooled", &trials, &BTreeMap::new())
                .expect("mean fallback resolves");
        assert_eq!(objectives["time_to_first_token:p95"], 500.0);
    }

    #[test]
    fn adaptive_trial_observation_skips_missing_fields_independently() {
        let schema = adaptive_cell_test_schema();
        let summary = json!({
            "output_token_throughput": {"avg": 42.5},
            "time_to_first_token": {"p95": "not-a-number"},
        });
        let observation = adaptive_trial_observation_from_summary(&summary, &schema);
        assert_eq!(observation.objectives["output_token_throughput:avg"], 42.5);
        assert!(
            !observation
                .objectives
                .contains_key("time_to_first_token:p95")
        );
        assert_eq!(
            observation.constraint_violations["sla:time_to_first_token:p95:lt:200"],
            None
        );
    }

    fn two_filter_schema() -> ObservationSchema {
        let filter = |key: &str, metric: &str, threshold: f64| Constraint {
            key: key.to_owned(),
            metric: metric.to_owned(),
            stat: ObservationStat::P95,
            operator: ConstraintOperator::Lt,
            threshold,
            tier: None,
        };
        ObservationSchema {
            objectives: vec![Objective {
                name: "output_token_throughput:avg".to_owned(),
                metric: "output_token_throughput".to_owned(),
                stat: ObservationStat::Avg,
                direction: ObjectiveDirection::Maximize,
                threshold: None,
            }],
            constraints: vec![
                filter(
                    "sla:time_to_first_token:p95:lt:200",
                    "time_to_first_token",
                    200.0,
                ),
                filter("sla:request_latency:p95:lt:500", "request_latency", 500.0),
            ],
        }
    }

    /// The cell verdict exactly as `adaptive_local_history_row` computes it:
    /// `adaptive_iteration_feasible` reads feasibility from the cell's
    /// per-trial violation maps, while the pooled mean still feeds the sampler.
    fn pooled_cell_is_feasible(
        schema: &ObservationSchema,
        trials: &[AdaptiveTrialObservation],
    ) -> bool {
        pool_adaptive_cell_observations(schema, "mean", trials, &BTreeMap::new())
            .expect("every objective resolves");
        let per_trial = adaptive_cell_trial_violations(trials);
        crate::sweep::search_history::adaptive_iteration_feasible(
            schema,
            "optuna",
            &per_trial.iter().collect::<Vec<_>>(),
        )
    }

    /// Oracle `iteration_feasibility` (`_sla_helpers.py`): a cell is feasible
    /// iff at least one successful trial satisfies every filter. One passing
    /// trial and one badly failing trial are therefore feasible, even though
    /// the signed violations average above zero.
    #[test]
    fn a_cell_with_one_passing_trial_is_feasible_despite_a_positive_pooled_mean() {
        let schema = two_filter_schema();
        let trials = vec![
            adaptive_trial(
                &[("output_token_throughput:avg", 40.0)],
                &[
                    ("sla:time_to_first_token:p95:lt:200", Some(-50.0)),
                    ("sla:request_latency:p95:lt:500", Some(-50.0)),
                ],
            ),
            adaptive_trial(
                &[("output_token_throughput:avg", 40.0)],
                &[
                    ("sla:time_to_first_token:p95:lt:200", Some(100.0)),
                    ("sla:request_latency:p95:lt:500", Some(100.0)),
                ],
            ),
        ];
        assert!(
            pooled_cell_is_feasible(&schema, &trials),
            "the first trial satisfies both filters, so the oracle verdict is feasible"
        );
    }

    /// The reverse mixed verdict: each filter is satisfied by a different
    /// trial and no single trial satisfies both, so the oracle verdict is
    /// infeasible even though both pooled means are negative.
    #[test]
    fn a_cell_no_single_trial_satisfies_is_infeasible_despite_negative_pooled_means() {
        let schema = two_filter_schema();
        let trials = vec![
            adaptive_trial(
                &[("output_token_throughput:avg", 40.0)],
                &[
                    ("sla:time_to_first_token:p95:lt:200", Some(-10.0)),
                    ("sla:request_latency:p95:lt:500", Some(5.0)),
                ],
            ),
            adaptive_trial(
                &[("output_token_throughput:avg", 40.0)],
                &[
                    ("sla:time_to_first_token:p95:lt:200", Some(5.0)),
                    ("sla:request_latency:p95:lt:500", Some(-10.0)),
                ],
            ),
        ];
        assert!(
            !pooled_cell_is_feasible(&schema, &trials),
            "no trial satisfies every filter, so the oracle verdict is infeasible"
        );
    }

    #[test]
    fn adaptive_summary_name_follows_an_authored_export_stem() {
        // A prefixed adaptive sweep writes `<stem>.json`, so the planner must
        // resolve that name rather than the unprefixed default, which does not
        // exist for the run and would exclude every trial from convergence.
        assert_eq!(adaptive_summary_name(None), "profile_export_aiperf.json");
        let prefixed = Artifacts {
            export_stem: Some("my bench".to_owned()),
            ..Artifacts::default()
        };
        assert_eq!(adaptive_summary_name(Some(&prefixed)), "my bench.json");
        let explicit = Artifacts {
            export_stem: Some("profile_export".to_owned()),
            ..Artifacts::default()
        };
        assert_eq!(
            adaptive_summary_name(Some(&explicit)),
            "profile_export.json",
            "an authored stem drops the `_aiperf` infix"
        );
    }

    #[test]
    fn prefixed_adaptive_trial_observation_reads_the_authored_stem() {
        // The planner's real read path, not just the name rule: a prefixed
        // trial writes `<stem>.json`, so the reader must resolve that file and
        // not the unprefixed default, which does not exist for the run and
        // would exclude every trial from convergence.
        let root = tempfile::tempdir().expect("artifact root");
        std::fs::write(
            root.path().join("sweep-e2e.json"),
            serde_json::to_vec(&serde_json::json!({
                "output_token_throughput": {"avg": 1234.5},
                "time_to_first_token": {"p95": 12.5},
            }))
            .unwrap(),
        )
        .unwrap();
        let artifacts = PinnedArtifactRoot::open(root.path()).expect("pin artifact root");
        let schema = adaptive_cell_test_schema();
        let prefixed = Artifacts {
            export_stem: Some("sweep-e2e".to_owned()),
            ..Artifacts::default()
        };
        let summary_name = adaptive_summary_name(Some(&prefixed));
        assert_eq!(summary_name, "sweep-e2e.json");
        let observation = read_adaptive_trial_observation(
            &summary_name,
            &artifacts,
            Path::new(""),
            root.path(),
            &schema,
        )
        .expect("read the prefixed adaptive summary");
        assert_eq!(
            observation.objectives["output_token_throughput:avg"],
            1234.5
        );
        // The hard-coded literal is absent from the prefixed run's directory, so
        // that lookup fails on exactly these inputs.
        assert!(
            read_adaptive_trial_observation(
                "profile_export_aiperf.json",
                &artifacts,
                Path::new(""),
                root.path(),
                &schema,
            )
            .is_err(),
            "the hard-coded summary name must not resolve for a prefixed trial"
        );
    }

    #[test]
    fn adaptive_observations_use_requested_stats_and_complete_constraint_keys() {
        let artifact_dir = tempfile::tempdir().expect("create artifact directory");
        std::fs::write(
            artifact_dir.path().join("profile_export_aiperf.json"),
            r#"{"output_token_throughput":{"avg":42.5,"p95":51.0},"time_to_first_token":{"p95":220.0},"request_throughput":{"avg":40.0}}"#,
        )
        .expect("write native summary");
        let schema = ObservationSchema {
            objectives: vec![
                Objective {
                    name: "output_token_throughput:avg".to_owned(),
                    metric: "output_token_throughput".to_owned(),
                    stat: ObservationStat::Avg,
                    direction: ObjectiveDirection::Maximize,
                    threshold: None,
                },
                Objective {
                    name: "output_token_throughput:p95".to_owned(),
                    metric: "output_token_throughput".to_owned(),
                    stat: ObservationStat::P95,
                    direction: ObjectiveDirection::Maximize,
                    threshold: None,
                },
            ],
            constraints: vec![
                Constraint {
                    key: "sla:time_to_first_token:p95:lt:200".to_owned(),
                    metric: "time_to_first_token".to_owned(),
                    stat: ObservationStat::P95,
                    operator: ConstraintOperator::Lt,
                    threshold: 200.0,
                    tier: None,
                },
                Constraint {
                    key: "outcome:request_throughput:eq:42".to_owned(),
                    metric: "request_throughput".to_owned(),
                    stat: ObservationStat::Avg,
                    operator: ConstraintOperator::Eq,
                    threshold: 42.0,
                    tier: None,
                },
            ],
        };
        let bytes = std::fs::read(artifact_dir.path().join("profile_export_aiperf.json"))
            .expect("read summary fixture");
        let (objectives, constraints) = adaptive_observations_from_summary(&bytes, &schema)
            .expect("read finite native observations");
        assert_eq!(objectives["output_token_throughput:avg"], 42.5);
        assert_eq!(objectives["output_token_throughput:p95"], 51.0);
        assert_eq!(
            constraints["sla:time_to_first_token:p95:lt:200"],
            Some(20.0)
        );
        assert_eq!(constraints["outcome:request_throughput:eq:42"], Some(2.0));
    }

    #[test]
    fn pooled_adaptive_percentiles_use_the_complete_sample_distribution() {
        assert_eq!(
            pooled_percentile(vec![40.0, 10.0, 30.0, 20.0], 0.5).unwrap(),
            25.0
        );
        assert!(pooled_percentile(Vec::new(), 0.95).is_err());
    }
}
