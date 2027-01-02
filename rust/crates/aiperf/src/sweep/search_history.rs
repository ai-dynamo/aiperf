// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The oracle-shaped `search_history.json` projection, shared by the local
//! `aiperf profile` adaptive-search path and the Kubernetes sweep controller.
//!
//! Both control planes record the same trajectory — one row per planner
//! proposal, in the order the planner proposed them — and both must publish it
//! in the schema the pinned oracle exporter writes (aiperf @ oracle-62510dc2b,
//! `write_search_history`). The row reduction
//! (feasibility, first breach, boundary, best trials) and the payload assembly
//! live here so the two paths cannot drift into two shapes; each path owns only
//! its own row construction, which differs because the Kubernetes controller
//! reduces durable per-child trial records while local profile reduces its
//! pooled per-iteration observation.

use std::collections::BTreeMap;

use aiperf_core::planner_protocol::{
    BoundaryConfidenceInterval, Constraint, ConstraintOperator, ObjectiveDirection,
    ObservationSchema,
};

use aiperf_core::planner_protocol::observation_stat_name;
use aiperf_workloads::resolve::config::analysis::AdaptiveSearchDescriptor;

/// One adaptive search iteration's projection into `search_history.json`: the
/// trial group sharing one variation index, reduced the same way the
/// Kubernetes sweep controller (`aiperf::kube::roles`) reduces it for the
/// helper replay, plus the per-trial constraint verdicts the trajectory's
/// feasibility and first-breach fields derive from.
pub struct AdaptiveSearchHistoryRow {
    pub iteration_idx: u32,
    pub parameters: BTreeMap<String, serde_json::Value>,
    pub objective_values: Option<Vec<f64>>,
    pub feasible: bool,
    pub per_trial_violations: Vec<BTreeMap<String, Option<f64>>>,
}

/// Mirror of the oracle's `trial_satisfies` over a recorded normalized
/// violation: satisfied iff the violation is present, finite, and strictly
/// negative for `lt`/`gt` (a violation of exactly zero fails the strict
/// comparison) or non-positive for `le`/`ge` (aiperf @ oracle-62510dc2b).
pub fn adaptive_constraint_satisfied(constraint: &Constraint, violation: Option<f64>) -> bool {
    match violation {
        Some(value) if value.is_finite() => match constraint.operator {
            ConstraintOperator::Lt | ConstraintOperator::Gt => value < 0.0,
            ConstraintOperator::Le | ConstraintOperator::Ge | ConstraintOperator::Eq => {
                value <= 0.0
            }
        },
        _ => false,
    }
}

/// Mirror of the oracle's `trial_satisfies` over one trial's recorded
/// normalized violations: satisfied iff every filter is satisfied. An absent
/// violation map (a trial that produced no observation) satisfies nothing.
pub fn adaptive_violations_satisfy(
    violations: &BTreeMap<String, Option<f64>>,
    filters: &[&Constraint],
) -> bool {
    filters.iter().all(|filter| {
        adaptive_constraint_satisfied(filter, violations.get(&filter.key).copied().flatten())
    })
}

/// Mirror of the oracle's `iteration_feasibility` collapse over one recorded
/// iteration: at least one successful trial satisfies every filter. Empty
/// filter sets are unconditionally feasible (aiperf @ `e978c608e`,
/// `_sla_helpers.py:181-198`), which is also Python's `all(())`. General
/// iteration feasibility uses this ANY-trial rule; tier bracket replay instead
/// evaluates pooled violations.
pub fn adaptive_filters_feasible(
    completed_violations: &[&BTreeMap<String, Option<f64>>],
    filters: &[&Constraint],
) -> bool {
    filters.is_empty()
        || completed_violations
            .iter()
            .any(|violations| adaptive_violations_satisfy(violations, filters))
}

/// Mirror of the oracle's `iteration_feasibility` over an iteration's recorded
/// per-trial verdicts. Multi-tier searches follow the oracle
/// `MultiTierPlanner`'s `feasible=any(tier_verdicts)`: each tier's verdict
/// applies the shared tier-less `sla:` filters plus the tier's own.
pub fn adaptive_iteration_feasible(
    schema: &ObservationSchema,
    planner: &str,
    completed_violations: &[&BTreeMap<String, Option<f64>>],
) -> bool {
    let shared: Vec<&Constraint> = schema
        .constraints
        .iter()
        .filter(|constraint| constraint.tier.is_none() && constraint.key.starts_with("sla:"))
        .collect();
    if planner == "multi_tier" {
        let mut tiers: Vec<&str> = Vec::new();
        for constraint in schema.constraints.iter() {
            if let Some(label) = constraint.tier.as_deref()
                && !tiers.contains(&label)
            {
                tiers.push(label);
            }
        }
        return tiers.iter().any(|label| {
            let filters: Vec<&Constraint> = schema
                .constraints
                .iter()
                .filter(|constraint| {
                    constraint.tier.as_deref() == Some(label)
                        || (constraint.tier.is_none() && constraint.key.starts_with("sla:"))
                })
                .collect();
            adaptive_filters_feasible(completed_violations, &filters)
        });
    }
    adaptive_filters_feasible(completed_violations, &shared)
}

/// Mirror of the oracle exporter's `_dominates`: no worse on every objective
/// and strictly better somewhere. Native rows always carry a full finite
/// objective vector (completion recording enforces it), so the oracle's
/// absent/poisoned-value incomparability guards reduce to "both present".
fn search_history_dominates(
    candidate: &AdaptiveSearchHistoryRow,
    other: &AdaptiveSearchHistoryRow,
    objectives: &[aiperf_core::planner_protocol::Objective],
) -> bool {
    let (Some(candidate_values), Some(other_values)) =
        (&candidate.objective_values, &other.objective_values)
    else {
        return false;
    };
    let mut strictly_better = false;
    for (index, objective) in objectives.iter().enumerate() {
        let (Some(candidate_value), Some(other_value)) =
            (candidate_values.get(index), other_values.get(index))
        else {
            return false;
        };
        let maximize = objective.direction == ObjectiveDirection::Maximize;
        if (maximize && candidate_value < other_value)
            || (!maximize && candidate_value > other_value)
        {
            return false;
        }
        strictly_better |= candidate_value != other_value;
    }
    strictly_better
}

/// Mirror of the oracle exporter's `_compute_best_trials`: feasibility-first
/// ranking — the argmax/argmin for one objective, the direction-aware
/// non-dominated set for many — over scored iterations, preferring feasible
/// ones and falling back to the full scored pool when none are feasible.
/// `None` when no iteration was scored. Ties keep the earliest iteration,
/// matching Python's `max`/`min`.
pub fn search_history_best_trials(
    rows: &[AdaptiveSearchHistoryRow],
    objectives: &[aiperf_core::planner_protocol::Objective],
) -> Option<Vec<serde_json::Value>> {
    let scored: Vec<&AdaptiveSearchHistoryRow> = rows
        .iter()
        .filter(|row| row.objective_values.is_some())
        .collect();
    let feasible: Vec<&AdaptiveSearchHistoryRow> =
        scored.iter().copied().filter(|row| row.feasible).collect();
    let pool: &[&AdaptiveSearchHistoryRow] = if feasible.is_empty() {
        &scored
    } else {
        &feasible
    };
    if pool.is_empty() {
        return None;
    }
    let serialize = |row: &AdaptiveSearchHistoryRow| {
        serde_json::json!({
            "iteration_idx": row.iteration_idx,
            "objective_values": row.objective_values,
            "variation_values": row.parameters,
            "feasible": row.feasible,
            "feasible_count": feasible.len(),
            "pareto_rank": 0,
        })
    };
    if objectives.len() == 1 {
        let maximize = objectives[0].direction == ObjectiveDirection::Maximize;
        // The pool was checked non-empty above, so reduce always yields.
        let best = pool.iter().copied().reduce(|best, row| {
            let best_value = best
                .objective_values
                .as_ref()
                .and_then(|values| values.first());
            let row_value = row
                .objective_values
                .as_ref()
                .and_then(|values| values.first());
            match (best_value, row_value) {
                (Some(best_value), Some(row_value))
                    if (maximize && row_value > best_value)
                        || (!maximize && row_value < best_value) =>
                {
                    row
                }
                _ => best,
            }
        })?;
        return Some(vec![serialize(best)]);
    }
    let mut front = Vec::new();
    'candidates: for (position, point) in pool.iter().enumerate() {
        for (other_position, candidate) in pool.iter().enumerate() {
            if other_position != position && search_history_dominates(candidate, point, objectives)
            {
                continue 'candidates;
            }
        }
        front.push(serialize(point));
    }
    Some(front)
}

/// Mirror of the oracle's `first_failing_filter`: the first configured SLA
/// filter (input order) that no successful trial at this iteration
/// satisfied, with `observed` the mean of the per-trial statistic recovered
/// from the recorded normalized violation and the filter's threshold (null
/// when no trial measured the metric).
fn search_history_first_breach(
    row: &AdaptiveSearchHistoryRow,
    descriptor: &AdaptiveSearchDescriptor,
) -> serde_json::Value {
    let schema = &descriptor.init.observation_schema;
    let filters: Vec<&Constraint> = schema
        .constraints
        .iter()
        .filter(|constraint| constraint.tier.is_none() && constraint.key.starts_with("sla:"))
        .collect();
    search_history_breach_for_filters(row, &filters)
}

/// Mirror of the oracle's `first_failing_filter` over one explicit filter list
/// in the order given: the first filter (input order) that no recorded trial at
/// this iteration satisfied, with `observed` the mean of the per-trial
/// statistic recovered from the recorded normalized violation and the filter's
/// threshold (null when no trial measured the metric). The multi-tier extension
/// passes each tier's effective filters (its own, then the global SLA filters),
/// which is the order the oracle's planner evaluates them in.
pub(crate) fn search_history_breach_for_filters(
    row: &AdaptiveSearchHistoryRow,
    filters: &[&Constraint],
) -> serde_json::Value {
    for filter in filters {
        let satisfied = row.per_trial_violations.iter().any(|violations| {
            adaptive_constraint_satisfied(filter, violations.get(&filter.key).copied().flatten())
        });
        if satisfied {
            continue;
        }
        let observed_values: Vec<f64> = row
            .per_trial_violations
            .iter()
            .filter_map(|violations| violations.get(&filter.key).copied().flatten())
            .filter(|violation| violation.is_finite())
            .map(|violation| match filter.operator {
                ConstraintOperator::Lt | ConstraintOperator::Le => violation + filter.threshold,
                ConstraintOperator::Gt | ConstraintOperator::Ge => filter.threshold - violation,
                // `eq` never keys an SLA filter; the absolute-distance
                // violation cannot be sign-recovered, so report the bound
                // side.
                ConstraintOperator::Eq => filter.threshold + violation,
            })
            .collect();
        let observed = (!observed_values.is_empty())
            .then(|| observed_values.iter().sum::<f64>() / observed_values.len() as f64);
        return serde_json::json!({
            "metric_tag": filter.metric,
            "stat": observation_stat_name(&filter.stat),
            "op": match filter.operator {
                ConstraintOperator::Lt => "lt",
                ConstraintOperator::Le => "le",
                ConstraintOperator::Gt => "gt",
                ConstraintOperator::Ge => "ge",
                ConstraintOperator::Eq => "eq",
            },
            "threshold": filter.threshold,
            "observed": observed,
        });
    }
    serde_json::Value::Null
}

/// Mirror of the oracle exporter's history-derived `_compute_boundary_summary`
/// — the fallback the exporter uses whenever the planner supplies no latched
/// bracket — for a 1-D search: the highest feasible and lowest infeasible
/// swept values. The planner-latched extras (`boundary_type`,
/// `binding_constraint`) are only ever planner-supplied, so a derived block
/// never carries them. Ties keep the earliest iteration, matching Python's
/// `max`/`min`.
fn search_history_boundary(
    rows: &[AdaptiveSearchHistoryRow],
    descriptor: &AdaptiveSearchDescriptor,
) -> Option<serde_json::Value> {
    let search_space = descriptor
        .search_history_config
        .get("search_space")?
        .as_array()?;
    if search_space.len() != 1 || rows.is_empty() {
        return None;
    }
    let swept_path = search_space.first()?.get("path")?.as_str()?;
    let swept = |row: &AdaptiveSearchHistoryRow| {
        row.parameters
            .get(swept_path)
            .and_then(serde_json::Value::as_f64)
    };
    let feasible_max = rows
        .iter()
        .filter(|row| row.feasible)
        .filter_map(|row| swept(row).map(|value| (value, row)))
        .reduce(|best, item| if item.0 > best.0 { item } else { best })
        .map(|(value, row)| {
            serde_json::json!({
                "value": value,
                "iteration_idx": row.iteration_idx,
                "objective_value": row
                    .objective_values
                    .as_ref()
                    .and_then(|values| values.first()),
            })
        });
    let infeasible_min = rows
        .iter()
        .filter(|row| !row.feasible)
        .filter_map(|row| swept(row).map(|value| (value, row)))
        .reduce(|best, item| if item.0 < best.0 { item } else { best })
        .map(|(value, row)| {
            serde_json::json!({
                "value": value,
                "iteration_idx": row.iteration_idx,
                "first_breach": search_history_first_breach(row, descriptor),
            })
        });
    if feasible_max.is_none() && infeasible_min.is_none() {
        return None;
    }
    Some(serde_json::json!({
        "swept_dim_path": swept_path,
        "feasible_max": feasible_max,
        "infeasible_min": infeasible_min,
    }))
}

/// Project rows into the trajectory's `iterations` array, deriving
/// `non_monotonic_warning` per the oracle's documented semantics for 1-D
/// searches: a feasible verdict at or above the latched infeasible minimum,
/// or an infeasible verdict at or below the latched feasible maximum
/// (aiperf @ oracle-62510dc2b). Searches over more than one dimension have no
/// swept axis to latch against and never warn.
pub fn search_history_iteration_payloads(
    rows: &[AdaptiveSearchHistoryRow],
    descriptor: &AdaptiveSearchDescriptor,
) -> Vec<serde_json::Value> {
    let swept_path = descriptor
        .search_history_config
        .get("search_space")
        .and_then(serde_json::Value::as_array)
        .filter(|space| space.len() == 1)
        .and_then(|space| space.first())
        .and_then(|dimension| dimension.get("path"))
        .and_then(serde_json::Value::as_str);
    let mut feasible_max: Option<f64> = None;
    let mut infeasible_min: Option<f64> = None;
    rows.iter()
        .map(|row| {
            let swept = swept_path
                .and_then(|path| row.parameters.get(path).and_then(serde_json::Value::as_f64));
            let warning = match (row.feasible, swept) {
                (true, Some(value)) => infeasible_min.is_some_and(|minimum| value >= minimum),
                (false, Some(value)) => feasible_max.is_some_and(|maximum| value <= maximum),
                _ => false,
            };
            if let Some(value) = swept {
                if row.feasible {
                    feasible_max = Some(feasible_max.map_or(value, |maximum| maximum.max(value)));
                } else {
                    infeasible_min =
                        Some(infeasible_min.map_or(value, |minimum| minimum.min(value)));
                }
            }
            serde_json::json!({
                "iteration_idx": row.iteration_idx,
                "variation_values": row.parameters,
                "objective_values": row.objective_values,
                "feasible": row.feasible,
                "non_monotonic_warning": warning,
            })
        })
        .collect()
}

/// Planner-latched boundary facts the helper reports at search completion.
///
/// The oracle's `SmoothIsotonicSLAPlanner.boundary_summary()` projects
/// `boundary_type` (`smooth` or `cliff`) and `binding_constraint` (the SLO key
/// with the worst sigma-normalized margin at termination) into
/// `search_history.json`. The native helper latches both while it runs the
/// cliff guard, but they exist only inside the planner process, so the
/// `search_complete` response carries them and the control plane forwards them
/// here, including `boundary_ci` after the replicate phase computes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlannerBoundary {
    /// `smooth` or `cliff`, when the smooth-isotonic policy latched one.
    pub boundary_type: Option<String>,
    /// The binding SLO key, when the smooth-isotonic policy latched one.
    pub binding_constraint: Option<String>,
    /// Bootstrap interval for the binding margin, when replicates produced one.
    pub boundary_ci: Option<BoundaryConfidenceInterval>,
}

impl PlannerBoundary {
    /// Build from a helper `search_complete` response, or `None` when it
    /// carried neither field (every non-smooth planner, and a smooth search
    /// that terminated before the fit phase latched a boundary).
    #[must_use]
    pub fn from_response(
        boundary_type: Option<String>,
        binding_constraint: Option<String>,
        boundary_ci: Option<BoundaryConfidenceInterval>,
    ) -> Option<Self> {
        (boundary_type.is_some() || binding_constraint.is_some() || boundary_ci.is_some())
            .then_some(Self {
                boundary_type,
                binding_constraint,
                boundary_ci,
            })
    }
}

/// Assemble the `search_history.json` document in the oracle exporter's
/// schema (aiperf @ oracle-62510dc2b, `write_search_history`). A multi-tier
/// trajectory additionally carries the `tier_results` / `tier_metadata`
/// extension blocks, replayed from the recorded rows by
/// [`aiperf::sweep::search_history_tiers::multi_tier_extension`].
///
/// One planner-latched surface remains oracle-only: a multi-tier
/// `boundary_summary` is planner-supplied in the oracle
/// (`MultiTierPlanner.boundary_summary`) and carries `non_monotonic_warning`,
/// `convergence_reason`, a null `feasible_max.objective_value`, and a
/// `first_breach` taken from the most-lenient tier's latched binding
/// constraint; the native block is history-derived. That is a planner-side
/// gap, not an export gap.
pub fn search_history_payload(
    descriptor: &AdaptiveSearchDescriptor,
    rows: &[AdaptiveSearchHistoryRow],
    convergence_reason: Option<&str>,
) -> serde_json::Value {
    search_history_payload_with_boundary(descriptor, rows, convergence_reason, None)
}

/// [`search_history_payload`] plus the smooth-isotonic planner-latched
/// boundary facts. The extras attach to the history-derived
/// `boundary_summary` exactly as the oracle's planner-precomputed summary
/// carries them, and only when that block exists (a 1-D search with at least
/// one latched verdict), matching the oracle's shape rules.
pub fn search_history_payload_with_boundary(
    descriptor: &AdaptiveSearchDescriptor,
    rows: &[AdaptiveSearchHistoryRow],
    convergence_reason: Option<&str>,
    boundary: Option<&PlannerBoundary>,
) -> serde_json::Value {
    let mut boundary_summary =
        search_history_boundary(rows, descriptor).unwrap_or(serde_json::Value::Null);
    if let (Some(boundary), Some(object)) = (boundary, boundary_summary.as_object_mut()) {
        if let Some(boundary_type) = &boundary.boundary_type {
            object.insert(
                "boundary_type".to_owned(),
                serde_json::Value::String(boundary_type.clone()),
            );
        }
        if let Some(binding_constraint) = &boundary.binding_constraint {
            object.insert(
                "binding_constraint".to_owned(),
                serde_json::Value::String(binding_constraint.clone()),
            );
        }
        // A non-finite pair is omitted rather than published. `serde_json`
        // renders NaN and infinities as `null`, so writing one would emit a
        // `boundary_ci` object whose ends are null — a shape no reader expects
        // and the protocol cannot carry. The producer guards its own emission;
        // this is the in-process consumer's own gate.
        if let Some(ci) = boundary.boundary_ci
            && ci.lo.is_finite()
            && ci.hi.is_finite()
        {
            object.insert(
                "boundary_ci".to_owned(),
                serde_json::json!({"lo": ci.lo, "hi": ci.hi}),
            );
        }
    }
    let mut payload = serde_json::json!({
        "config": descriptor.search_history_config.clone(),
        "iterations": search_history_iteration_payloads(rows, descriptor),
        "best_trials": search_history_best_trials(
            rows,
            &descriptor.init.observation_schema.objectives,
        )
        .map(serde_json::Value::Array)
        .unwrap_or(serde_json::Value::Null),
        "boundary_summary": boundary_summary,
        "recipe": descriptor.recipe_name.clone(),
        "convergence_reason": convergence_reason,
    });
    if let Some(extension) = crate::sweep::search_history_tiers::multi_tier_extension(
        descriptor,
        rows,
        convergence_reason,
    ) {
        payload["tier_results"] = extension.tier_results;
        payload["tier_metadata"] = extension.tier_metadata;
    }
    payload
}
