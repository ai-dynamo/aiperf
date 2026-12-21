// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The multi-tier `search_history.json` extension blocks.
//!
//! The oracle's `write_search_history` appends three blocks when the resolved
//! planner is its `MultiTierPlanner`: `config.tiers` (authored by the config
//! projection), `tier_results`, and `tier_metadata`. The first is already part
//! of the `config` block; the other two are planner state, and the native
//! control planes publish `search_history.json` from the durable trial record
//! rather than from a live planner handle.
//!
//! This module reconstructs the planner's per-tier bracket bookkeeping over the
//! recorded trajectory so both control planes publish the same extension from
//! the same rows. It is a *reporting* replay: it never selects a probe and it
//! owns no search behaviour.
//!
//! # Replay the planner's `tell` and evidenced ask-side latches
//!
//! The native product executes the planner shim's mirror of Python AIPerf's
//! `MultiTierPlanner`. Replaying terminal outcomes reconstructs its tell-side
//! bookkeeping. A subsequent row proves another ask occurred; the run-level
//! `multi_tier_all_converged` reason proves a terminal ask occurred. Only those
//! asks are replayed, so budget exhaustion and cancellation cannot invent a
//! final latch. Helper restoration also executes the live ask/tell sequence,
//! requiring each regenerated proposal to match its recorded fingerprint.
//! This module mirrors the oracle (aiperf @ `e978c608e`, `search_planner`):
//!
//! * `tell()` (`multi_tier_planner`) is `_evaluate_all_tiers` →
//!   `_propagate_ordering` → `_check_bracket_convergence` →
//!   `_advance_bracket_phase` while the bracket ramp is still running.
//! * A tier that is already converged is skipped *before* its `probe_count`
//!   advances (`multi_tier_planner`), so a converged tier stops
//!   contributing evaluations while the run keeps probing for the others.
//! * A verdict uses the oracle's ANY-trial collapse: at least one successful
//!   trial must satisfy every effective filter. Margins and binding diagnostics
//!   independently use the helper's pooled observation.
//! * A tier converges when `gap <= 1` or `gap / infeasible_min` is below the
//!   relative precision target (`multi_tier_planner`), which is
//!   `Environment.SEARCH_PLANNER.SLA_PRECISION_DEFAULT = 0.05`
//!   (`common::environment`). At `feasible_max = 50` and
//!   `infeasible_min = 52` that is `2/52 = 3.85%`, so the tier converges at 50
//!   and a later probe at 51 is never made.
//! * Inverted evidence (`feasible_max >= infeasible_min`) is non-monotonic: the
//!   stale `infeasible_min` and `binding_constraint` are cleared and the search
//!   continues (`multi_tier_planner`). An inverted bracket therefore
//!   reports `bracket_upper: null` (`multi_tier_planner`) instead of
//!   being silently re-derived as a value above `feasible_max`.
//! * A tier's effective filters are its own plus the shared tier-less `sla:`
//!   constraints (`multi_tier_planner`); the separate `outcome:`
//!   BO-scoring gates are not part of any tier (`planner_shim`).
//! * Run-level termination is `multi_tier_all_converged` (including the no-pass
//!   and no-failure latches) or `max_iterations`. The former permits replay of
//!   the final ask; it is not copied into any tier's status or reason.
//!
//! One field cannot be reproduced. `TierResult.boundary_metrics` is built from
//! the raw `RunResult.summary_metrics` of the boundary probe
//! (`MultiTierPlanner._extract_boundary_metrics`); the durable trial record
//! carries only the normalized constraint violations and the objective vector,
//! so the native extension reports `boundary_metrics: null` rather than
//! inventing a metric summary.
//!
//! The replay's per-tier verdicts use the row's recorded per-trial violation
//! maps, which are the oracle's any-successful-trial evidence: the Kubernetes
//! controller records one map per completed child and the local `aiperf profile`
//! path records one per trial that produced a readable observation
//! (`trial_constraint_violations` on the journaled outcome). A tier is feasible
//! at a value when at least one trial satisfied every one of its filters; the
//! pooled mean the sampler reads never decides a verdict.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_core::planner_protocol::{Constraint, ConstraintOperator, ObservationSchema};

use crate::sweep::search_history::{
    AdaptiveSearchHistoryRow, adaptive_filters_feasible, search_history_breach_for_filters,
};
use aiperf_core::planner_protocol::observation_stat_name;
use aiperf_workloads::resolve::config::analysis::AdaptiveSearchDescriptor;

/// `Environment.SEARCH_PLANNER.SLA_PRECISION_DEFAULT`
/// (`common::environment`): the relative bracket width the
/// planner treats as resolved.
const MULTI_TIER_PRECISION_DEFAULT: f64 = 0.05;

/// Per-tier latches. Each is also the tier's reported `convergence_reason`
/// (`multi_tier_planner`).
const PRECISION_REACHED: &str = "multi_tier_precision_reached";
const NO_PASS_IN_RANGE: &str = "no_pass_in_range";
const NO_FAILURE_IN_RANGE: &str = "no_failure_in_range";

/// One tier's mutable bracket state (the oracle's `BracketState`,
/// `multi_tier_models`).
struct TierBracket {
    label: String,
    /// The tier's own filters only — what the ordering detector compares
    /// (`multi_tier_ordering`).
    own_filters: Vec<Constraint>,
    /// The tier's own filters followed by the shared tier-less `sla:` filters,
    /// the oracle's `tier.filters + global_filters`
    /// (`multi_tier_planner`).
    filters: Vec<Constraint>,
    /// Highest swept value with a feasible ANY-trial verdict.
    feasible_max: Option<i64>,
    /// Lowest swept value with an infeasible ANY-trial verdict.
    infeasible_min: Option<i64>,
    /// Whether the boundary is resolved. A converged tier stops absorbing.
    converged: bool,
    /// Why the tier converged, in the planner's vocabulary.
    convergence_reason: Option<&'static str>,
    /// First filter breached at `infeasible_min` (`first_failing_filter`).
    binding_constraint: Option<serde_json::Value>,
    /// Probes that contributed to this tier's bracket (converged probes do not
    /// count).
    probe_count: u32,
    /// Non-monotonic evidence was observed for this tier. The oracle reports it
    /// through the planner-latched `boundary_summary`, which the native block
    /// does not carry; the replay keeps it only for diagnostic logging.
    non_monotonic_warning: bool,
}

impl TierBracket {
    fn new(label: &str, own_filters: Vec<Constraint>, shared: &[Constraint]) -> Self {
        let mut filters = own_filters.clone();
        filters.extend(shared.iter().cloned());
        Self {
            label: label.to_owned(),
            own_filters,
            filters,
            feasible_max: None,
            infeasible_min: None,
            converged: false,
            convergence_reason: None,
            binding_constraint: None,
            probe_count: 0,
            non_monotonic_warning: false,
        }
    }
}

/// Tier ordering inference (the oracle's `TierOrderingDetector`). `pairs` is in
/// detection order — strict index major, lenient index minor
/// (`multi_tier_ordering`) — and `disabled` records pairs whose
/// inferred bounds contradicted the evidence (the same planner).
#[derive(Default)]
struct TierOrdering {
    pairs: Vec<(usize, usize)>,
    disabled: BTreeSet<(usize, usize)>,
}

impl TierOrdering {
    fn active_pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pairs
            .iter()
            .copied()
            .filter(|pair| !self.disabled.contains(pair))
    }
}

/// The bracket ramp is still running, or the run has moved to bisection
/// (`multi_tier_planner`). The two terminal latches leave the
/// phase at `Bracket` exactly as the oracle does; they also end the run, so no
/// further row can be absorbed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Bracket,
    Bisect,
}

/// Whether one recorded row is a completed iteration. The native rows are
/// reduced from completed children only, and the shim scores every tier as
/// infeasible unless the trial's terminal state is `complete`
/// (`planner_shim`).
fn iteration_complete(row: &AdaptiveSearchHistoryRow) -> bool {
    row.objective_values.is_some()
}

/// The value the row swept, as the planner's integer lattice point
/// (`multi_tier_planner` casts both the bounds and every proposed
/// value to `int`).
fn swept_value(row: &AdaptiveSearchHistoryRow, path: &str) -> Option<i64> {
    row.parameters
        .get(path)
        .and_then(serde_json::Value::as_f64)
        .map(|value| value as i64)
}

/// Reconstruct the helper's pooled map for margins and binding diagnostics,
/// never for the ANY-trial verdict. Both local and Kubernetes producers average
/// only measured values; a constraint is unknown only when no trial measured it.
fn pooled_diagnostic_row(
    row: &AdaptiveSearchHistoryRow,
    schema: &ObservationSchema,
) -> AdaptiveSearchHistoryRow {
    let violations = schema
        .constraints
        .iter()
        .map(|constraint| {
            let values = row
                .per_trial_violations
                .iter()
                .filter_map(|trial| trial.get(&constraint.key).copied().flatten())
                .collect::<Vec<_>>();
            let mean =
                (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64);
            (constraint.key.clone(), mean)
        })
        .collect();
    AdaptiveSearchHistoryRow {
        iteration_idx: row.iteration_idx,
        parameters: row.parameters.clone(),
        objective_values: row.objective_values.clone(),
        feasible: row.feasible,
        per_trial_violations: vec![violations],
    }
}

/// A completed iteration is feasible iff at least one successful trial
/// satisfies every effective filter; unknown values cannot satisfy a filter.
fn tier_feasible(
    complete: bool,
    trials: &[&BTreeMap<String, Option<f64>>],
    filters: &[Constraint],
) -> bool {
    if !complete {
        return false;
    }
    let filters: Vec<&Constraint> = filters.iter().collect();
    adaptive_filters_feasible(trials, &filters)
}

/// The oracle's `first_failing_filter` (`_sla_helpers`) over the
/// recorded per-trial violations, or `None` when every filter was satisfied.
fn first_failing_filter(
    row: &AdaptiveSearchHistoryRow,
    filters: &[Constraint],
) -> Option<serde_json::Value> {
    let filters: Vec<&Constraint> = filters.iter().collect();
    let breach = search_history_breach_for_filters(row, &filters);
    (!breach.is_null()).then_some(breach)
}

/// `(metric_tag, stat)` is the ordering detector's comparison axis
/// (`multi_tier_ordering`).
fn filter_axis(constraint: &Constraint) -> (String, &'static str) {
    (
        constraint.metric.clone(),
        observation_stat_name(&constraint.stat),
    )
}

/// Whether `strict` is harder than `lenient` on every declared axis
/// (`multi_tier_ordering`). Both tiers must declare exactly the same
/// `(metric_tag, stat)` set and every operator must match.
fn strictly_harder(strict: &[Constraint], lenient: &[Constraint]) -> bool {
    let axes = |filters: &[Constraint]| -> BTreeSet<(String, &'static str)> {
        filters.iter().map(filter_axis).collect()
    };
    if axes(strict) != axes(lenient) {
        return false;
    }
    // Python builds a dict, so a duplicated axis keeps its last declaration.
    let mut lenient_by_axis: BTreeMap<(String, &'static str), &Constraint> = BTreeMap::new();
    for filter in lenient {
        lenient_by_axis.insert(filter_axis(filter), filter);
    }
    strict.iter().all(|filter| {
        let Some(other) = lenient_by_axis.get(&filter_axis(filter)) else {
            return false;
        };
        if filter.operator != other.operator {
            return false;
        }
        match filter.operator {
            ConstraintOperator::Gt | ConstraintOperator::Ge => filter.threshold > other.threshold,
            ConstraintOperator::Lt | ConstraintOperator::Le => filter.threshold < other.threshold,
            ConstraintOperator::Eq => false,
        }
    })
}

/// Detect ordering pairs over the tiers' own filters
/// (`multi_tier_planner`, `multi_tier_ordering`).
fn detect_ordering(tiers: &[TierBracket]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for strict in 0..tiers.len() {
        for lenient in 0..tiers.len() {
            if strict == lenient {
                continue;
            }
            if strictly_harder(&tiers[strict].own_filters, &tiers[lenient].own_filters) {
                pairs.push((strict, lenient));
            }
        }
    }
    pairs
}

/// Latch one tier's bounds from a verdict (`multi_tier_planner`).
fn update_bracket(
    bracket: &mut TierBracket,
    value: i64,
    feasible: bool,
    row: &AdaptiveSearchHistoryRow,
) {
    if feasible {
        // A feasible verdict at or above the known failure point means the SLA
        // boundary is not monotonic for this tier; the oracle keeps the
        // observation and only warns.
        if bracket.infeasible_min.is_some_and(|min| value >= min) {
            bracket.non_monotonic_warning = true;
        }
        if bracket.feasible_max.is_none_or(|max| value > max) {
            bracket.feasible_max = Some(value);
        }
        return;
    }
    if bracket.feasible_max.is_some_and(|max| value <= max) {
        bracket.non_monotonic_warning = true;
    }
    if bracket.infeasible_min.is_none_or(|min| value < min) {
        bracket.infeasible_min = Some(value);
        // A non-complete outcome can carry a fully satisfied map, so only a
        // real breach replaces the recorded constraint.
        if let Some(breach) = first_failing_filter(row, &bracket.filters) {
            bracket.binding_constraint = Some(breach);
        }
    }
}

/// Whether the pair's bounds contradict the assumed ordering
/// (`multi_tier_ordering`).
fn bracket_inverted(feasible_max: Option<i64>, infeasible_min: Option<i64>) -> bool {
    matches!(
        (feasible_max, infeasible_min),
        (Some(feasible_max), Some(infeasible_min)) if feasible_max >= infeasible_min
    )
}

fn check_contradiction(
    brackets: &[TierBracket],
    ordering: &mut TierOrdering,
    strict_idx: usize,
    lenient_idx: usize,
) {
    let strict = &brackets[strict_idx];
    let lenient = &brackets[lenient_idx];
    let contradiction = bracket_inverted(strict.feasible_max, lenient.infeasible_min)
        || bracket_inverted(lenient.feasible_max, lenient.infeasible_min)
        || bracket_inverted(strict.feasible_max, strict.infeasible_min);
    if contradiction {
        ordering.disabled.insert((strict_idx, lenient_idx));
    }
}

fn propagate_fail(
    brackets: &mut [TierBracket],
    ordering: &mut TierOrdering,
    failed_idx: usize,
    value: i64,
) {
    let pairs: Vec<(usize, usize)> = ordering.active_pairs().collect();
    for (strict_idx, lenient_idx) in pairs {
        if lenient_idx != failed_idx {
            continue;
        }
        let bracket = &mut brackets[strict_idx];
        if bracket.converged {
            continue;
        }
        if bracket.infeasible_min.is_none_or(|min| value < min) {
            bracket.infeasible_min = Some(value);
            check_contradiction(brackets, ordering, strict_idx, lenient_idx);
        }
    }
}

fn propagate_pass(
    brackets: &mut [TierBracket],
    ordering: &mut TierOrdering,
    passed_idx: usize,
    value: i64,
) {
    let pairs: Vec<(usize, usize)> = ordering.active_pairs().collect();
    for (strict_idx, lenient_idx) in pairs {
        if strict_idx != passed_idx {
            continue;
        }
        let bracket = &mut brackets[lenient_idx];
        if bracket.converged {
            continue;
        }
        if bracket.feasible_max.is_none_or(|max| value > max) {
            bracket.feasible_max = Some(value);
            check_contradiction(brackets, ordering, strict_idx, lenient_idx);
        }
    }
}

/// Propagate this probe's verdicts through the active ordering pairs
/// (`multi_tier_planner`). A pair disabled earlier in the same
/// probe stops participating immediately, exactly as the oracle's per-verdict
/// `ordered_pairs` lookup does.
fn propagate_ordering(
    brackets: &mut [TierBracket],
    ordering: &mut TierOrdering,
    value: i64,
    verdicts: &[bool],
) {
    for (index, &feasible) in verdicts.iter().enumerate() {
        if brackets[index].converged {
            continue;
        }
        if feasible {
            propagate_pass(brackets, ordering, index, value);
        } else {
            propagate_fail(brackets, ordering, index, value);
        }
    }
}

/// Mark tiers converged when the bracket is precise enough
/// (`multi_tier_planner`).
fn check_bracket_convergence(brackets: &mut [TierBracket]) {
    for bracket in brackets.iter_mut() {
        if bracket.converged {
            continue;
        }
        let (Some(feasible_max), Some(infeasible_min)) =
            (bracket.feasible_max, bracket.infeasible_min)
        else {
            continue;
        };
        if feasible_max >= infeasible_min {
            // Non-monotonic evidence contradicts the boundary: clear the stale
            // failure point and keep searching.
            bracket.non_monotonic_warning = true;
            bracket.infeasible_min = None;
            bracket.binding_constraint = None;
            continue;
        }
        let gap = infeasible_min - feasible_max;
        if gap <= 1 {
            bracket.converged = true;
            bracket.convergence_reason = Some(PRECISION_REACHED);
        } else if infeasible_min > 0 {
            let relative = gap as f64 / infeasible_min as f64;
            if relative < MULTI_TIER_PRECISION_DEFAULT {
                bracket.converged = true;
                bracket.convergence_reason = Some(PRECISION_REACHED);
            }
        }
    }
}

/// The all-pass branch of the bracket ramp: keep doubling, or latch
/// `no_failure_in_range` at the top of the domain
/// (`multi_tier_planner`).
fn handle_all_pass(brackets: &mut [TierBracket], value: i64, hi: i64) {
    if value < hi {
        // The next ramp probe advances toward `hi`; no bracket changes here.
        return;
    }
    for bracket in brackets.iter_mut() {
        if bracket.converged {
            continue;
        }
        bracket.feasible_max = Some(bracket.feasible_max.map_or(hi, |max| max.max(hi)));
        bracket.converged = true;
        bracket.convergence_reason = Some(NO_FAILURE_IN_RANGE);
    }
}

/// Advance or finish the exponential ramp (`multi_tier_planner`).
/// Once the run is in `Bisect` this never runs again, matching the oracle's
/// `if self._phase == "bracket"` guard.
fn advance_bracket_phase(
    brackets: &mut [TierBracket],
    phase: &mut Phase,
    value: i64,
    verdicts: &[bool],
    hi: i64,
) {
    if *phase != Phase::Bracket {
        return;
    }
    if verdicts.iter().all(|feasible| *feasible) {
        handle_all_pass(brackets, value, hi);
        return;
    }
    if !brackets
        .iter()
        .any(|bracket| bracket.feasible_max.is_some())
    {
        // Nothing passed anywhere: no boundary exists inside the domain.
        for bracket in brackets.iter_mut() {
            if !bracket.converged {
                bracket.converged = true;
                bracket.convergence_reason = Some(NO_PASS_IN_RANGE);
            }
        }
        return;
    }
    *phase = Phase::Bisect;
}

/// Replay only the state changes of an evidenced ask, without choosing a probe.
/// The allocator takes precedence over missing-bound scanning; that scan stops
/// at the first tier able to propose a value. Later tiers must not latch early.
fn replay_ask_latches(brackets: &mut [TierBracket], phase: Phase, lo: i64, hi: i64) {
    if phase == Phase::Bracket || brackets.iter().all(|bracket| bracket.converged) {
        return;
    }
    if brackets.iter().any(|bracket| {
        !bracket.converged
            && matches!(
                (bracket.feasible_max, bracket.infeasible_min),
                (Some(lower), Some(upper)) if upper > lower
            )
    }) {
        // Tell-side convergence already resolved every gap <= 1 bracket.
        return;
    }
    for bracket in brackets.iter_mut().filter(|bracket| !bracket.converged) {
        match (bracket.feasible_max, bracket.infeasible_min) {
            (Some(lower), None) => {
                if lower.saturating_mul(2).min(hi) > lower {
                    return;
                }
                bracket.feasible_max = Some(hi);
                bracket.converged = true;
                bracket.convergence_reason = Some(NO_FAILURE_IN_RANGE);
            }
            (None, Some(upper)) => {
                // Python's integer division rounds toward negative infinity.
                if upper.div_euclid(2).max(lo) < upper {
                    return;
                }
            }
            _ => {}
        }
    }
}

/// The tier's reported status, derived from its own latch
/// (`multi_tier_planner`).
fn tier_convergence_status(bracket: &TierBracket) -> &'static str {
    if !bracket.converged {
        return "partial";
    }
    match bracket.convergence_reason {
        Some(PRECISION_REACHED) => "converged",
        Some(NO_PASS_IN_RANGE) => "no_pass_in_range",
        Some(NO_FAILURE_IN_RANGE) => "no_failure_in_range",
        _ => "converged",
    }
}

fn filter_json(filter: &Constraint) -> serde_json::Value {
    serde_json::json!({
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
    })
}

/// The authored tier labels in declaration order, with each tier's own filters
/// and the shared tier-less `sla:` filters resolved from the planner's
/// observation schema. A tier-less `outcome:` gate is a BO scoring constraint,
/// not a tier filter, and is excluded (`planner_shim`).
fn tier_brackets(
    descriptor: &AdaptiveSearchDescriptor,
    schema: &ObservationSchema,
) -> Option<Vec<TierBracket>> {
    let labels = descriptor
        .search_history_config
        .get("tiers")?
        .as_array()?
        .iter()
        .map(|tier| tier.get("label")?.as_str().map(str::to_owned))
        .collect::<Option<Vec<_>>>()?;
    let shared: Vec<Constraint> = schema
        .constraints
        .iter()
        .filter(|constraint| constraint.tier.is_none() && constraint.key.starts_with("sla:"))
        .cloned()
        .collect();
    Some(
        labels
            .into_iter()
            .map(|label| {
                let own: Vec<Constraint> = schema
                    .constraints
                    .iter()
                    .filter(|constraint| constraint.tier.as_deref() == Some(label.as_str()))
                    .cloned()
                    .collect();
                TierBracket::new(&label, own, &shared)
            })
            .collect(),
    )
}

/// The replay's outcome: the per-tier records and the run-level tier metadata.
pub struct MultiTierExtension {
    pub tier_results: serde_json::Value,
    pub tier_metadata: serde_json::Value,
}

/// Replay the planner's per-tier bracket bookkeeping over the recorded
/// trajectory and project `tier_results` / `tier_metadata`. The run-level
/// `convergence_reason` permits a final ask-side latch only when it confirms
/// the helper returned `multi_tier_all_converged`.
///
/// Returns `None` when the resolved planner is not the multi-tier planner, when
/// the search space is not the single integer dimension that planner requires,
/// or when the descriptor carries no authored tiers.
pub fn multi_tier_extension(
    descriptor: &AdaptiveSearchDescriptor,
    rows: &[AdaptiveSearchHistoryRow],
    convergence_reason: Option<&str>,
) -> Option<MultiTierExtension> {
    if descriptor.init.planner != "multi_tier" {
        return None;
    }
    let schema = &descriptor.init.observation_schema;
    let search_space = descriptor
        .search_history_config
        .get("search_space")?
        .as_array()?;
    if search_space.len() != 1 {
        return None;
    }
    let dimension = search_space.first()?;
    let swept_path = dimension.get("path")?.as_str()?.to_owned();
    let lo = dimension.get("lo")?.as_f64()? as i64;
    let hi = dimension.get("hi")?.as_f64()? as i64;
    let mut tiers = tier_brackets(descriptor, schema)?;
    if tiers.is_empty() {
        return None;
    }

    let mut ordering = TierOrdering {
        pairs: detect_ordering(&tiers),
        disabled: BTreeSet::new(),
    };
    let mut phase = Phase::Bracket;

    for row in rows {
        let Some(value) = swept_value(row, &swept_path) else {
            continue;
        };
        replay_ask_latches(&mut tiers, phase, lo, hi);
        let trials: Vec<&BTreeMap<String, Option<f64>>> = row.per_trial_violations.iter().collect();
        let diagnostics = (trials.len() > 1).then(|| pooled_diagnostic_row(row, schema));
        let diagnostic_row = diagnostics.as_ref().unwrap_or(row);
        let complete = iteration_complete(row);
        let verdicts: Vec<bool> = tiers
            .iter()
            .map(|tier| tier_feasible(complete, &trials, &tier.filters))
            .collect();
        for (bracket, &feasible) in tiers.iter_mut().zip(&verdicts) {
            // A converged tier stops contributing before its count advances.
            if bracket.converged {
                continue;
            }
            bracket.probe_count += 1;
            update_bracket(bracket, value, feasible, diagnostic_row);
        }
        propagate_ordering(&mut tiers, &mut ordering, value, &verdicts);
        check_bracket_convergence(&mut tiers);
        advance_bracket_phase(&mut tiers, &mut phase, value, &verdicts, hi);
    }

    // Only the helper's terminal response proves the final ask ran. A budget
    // limit, cancellation, abort, or incremental publication does not.
    if convergence_reason == Some("multi_tier_all_converged") {
        replay_ask_latches(&mut tiers, phase, lo, hi);
    }

    // The oracle surfaces this flag through the planner-latched
    // `boundary_summary`, which the native history-derived block does not
    // carry. Report it for diagnosis without inventing an artifact field.
    for tier in &tiers {
        if tier.non_monotonic_warning {
            tracing::debug!(
                tier = tier.label.as_str(),
                "multi-tier replay observed non-monotonic SLA evidence"
            );
        }
    }

    let tier_results = tiers
        .iter()
        .map(|tier| {
            // An inverted bracket is meaningless: report no upper bound rather
            // than a value that contradicts the lower one.
            let bracket_upper = match (tier.feasible_max, tier.infeasible_min) {
                (Some(lower), Some(upper)) if upper <= lower => None,
                (_, upper) => upper,
            };
            serde_json::json!({
                "label": tier.label,
                "boundary_concurrency": tier.feasible_max,
                "convergence_status": tier_convergence_status(tier),
                "convergence_reason": tier.convergence_reason,
                "binding_constraint": tier.binding_constraint,
                "bracket_lower": tier.feasible_max,
                "bracket_upper": bracket_upper,
                "confidence_interval": serde_json::Value::Null,
                "probe_count": tier.probe_count,
                "boundary_metrics": serde_json::Value::Null,
                "filters": tier.filters.iter().map(filter_json).collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();

    let active: Vec<(usize, usize)> = ordering.active_pairs().collect();
    let ordering_pairs = if active.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::Value::Array(
            active
                .iter()
                .map(|&(strict, lenient)| {
                    serde_json::json!({
                        "strict": tiers[strict].label,
                        "lenient": tiers[lenient].label,
                    })
                })
                .collect(),
        )
    };
    let tier_metadata = serde_json::json!({
        "actual_probe_count": rows.len(),
        "tier_evaluation_count": tiers.iter().map(|tier| tier.probe_count).sum::<u32>(),
        "ordering_detected": !active.is_empty(),
        "ordering_pairs": ordering_pairs,
    });
    Some(MultiTierExtension {
        tier_results: serde_json::Value::Array(tier_results),
        tier_metadata,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;

    const SWEPT: &str = "phases.profiling.concurrency";

    /// Two ordered tiers over one integer dimension: `preferred` (ttft p95
    /// `le` 200) is strictly harder than `acceptable` (`le` 400).
    const TIERED_YAML: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: bayesian\n  maxIterations: 6\n  nInitialPoints: 1\n  searchSpace:\n    - {path: phases.profiling.concurrency, lo: 1, hi: 512, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n  slaTiers:\n    - {label: preferred, orderingRank: 0, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}]}\n    - {label: acceptable, orderingRank: 1, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 400.0}]}\n";

    /// The `[1, 64]` domain and `250`/`450` millisecond tiers the multi-tier
    /// e2e drives. The thresholds leave a wide margin around the scripted
    /// 350 ms "preferred fails, acceptable passes" measurement.
    const SHIM_YAML: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: bayesian\n  maxIterations: 20\n  nInitialPoints: 1\n  searchSpace:\n    - {path: phases.profiling.concurrency, lo: 1, hi: 64, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n  slaTiers:\n    - {label: preferred, orderingRank: 0, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 250.0}]}\n    - {label: acceptable, orderingRank: 1, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 450.0}]}\n";

    /// Three independent metrics avoid ordering propagation, isolating the
    /// ask-side replay between recorded rows.
    const THREE_METRIC_YAML: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: bayesian\n  maxIterations: 20\n  nInitialPoints: 1\n  searchSpace:\n    - {path: phases.profiling.concurrency, lo: 1, hi: 64, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n  slaTiers:\n    - {label: x, orderingRank: 0, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 100.0}]}\n    - {label: y, orderingRank: 1, filters: [{metric_tag: request_latency, stat: p95, op: le, threshold: 200.0}]}\n    - {label: z, orderingRank: 2, filters: [{metric_tag: inter_token_latency, stat: p95, op: le, threshold: 300.0}]}\n";

    /// The tiered descriptor plus a BO-only `outcome:` gate.
    const OUTCOME_YAML: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: bayesian\n  maxIterations: 6\n  nInitialPoints: 1\n  searchSpace:\n    - {path: phases.profiling.concurrency, lo: 1, hi: 512, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n  outcomeConstraints:\n    - {metric: request_error_rate, op: \">=\", bound: 0.5}\n  slaTiers:\n    - {label: preferred, orderingRank: 0, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}]}\n    - {label: acceptable, orderingRank: 1, filters: [{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 400.0}]}\n";

    /// The exact proposal sequence the planner shim emits for the e2e's
    /// positional TTFT script, with each tier's normalized violation
    /// (`observed - threshold`). `preferred` converges at 50 (`[50, 52]`,
    /// 3.85% < 5%) and skips the final probe.
    const SHIM_TRAJECTORY: &[(i64, f64, f64)] = &[
        (1, -240.0, -440.0),
        (2, -240.0, -440.0),
        (4, -240.0, -440.0),
        (8, -240.0, -440.0),
        (16, -240.0, -440.0),
        (32, -240.0, -440.0),
        (64, 550.0, 350.0),
        (48, -240.0, -440.0),
        (56, 100.0, -100.0),
        (52, 100.0, -100.0),
        (60, 550.0, 350.0),
        (50, -240.0, -440.0),
        (58, 100.0, -100.0),
    ];

    fn descriptor_from_yaml(yaml: &str) -> AdaptiveSearchDescriptor {
        aiperf_workloads::resolve::config::analysis::adaptive_search_descriptor(yaml)
            .expect("decode the adaptive-search descriptor")
    }

    fn tier_key(descriptor: &AdaptiveSearchDescriptor, label: &str) -> String {
        descriptor
            .init
            .observation_schema
            .constraints
            .iter()
            .find(|constraint| constraint.tier.as_deref() == Some(label))
            .expect("the descriptor declares the tier")
            .key
            .clone()
    }

    /// One trial's normalized violations for the two authored tiers (negative
    /// satisfies `le`).
    fn trial_map(
        descriptor: &AdaptiveSearchDescriptor,
        preferred: f64,
        acceptable: f64,
    ) -> BTreeMap<String, Option<f64>> {
        BTreeMap::from([
            (tier_key(descriptor, "preferred"), Some(preferred)),
            (tier_key(descriptor, "acceptable"), Some(acceptable)),
        ])
    }

    fn history_row(
        iteration_idx: u32,
        value: i64,
        trials: Vec<BTreeMap<String, Option<f64>>>,
    ) -> AdaptiveSearchHistoryRow {
        let feasible = trials.iter().any(|violations| {
            violations
                .values()
                .any(|violation| violation.is_some_and(|value| value < 0.0))
        });
        AdaptiveSearchHistoryRow {
            iteration_idx,
            parameters: BTreeMap::from([(SWEPT.to_owned(), json!(value))]),
            objective_values: Some(vec![1000.0 - f64::from(iteration_idx)]),
            feasible,
            per_trial_violations: trials,
        }
    }

    /// One single-trial recorded iteration: the swept value plus each tier's
    /// normalized violation.
    fn row(
        descriptor: &AdaptiveSearchDescriptor,
        iteration_idx: u32,
        value: i64,
        preferred: f64,
        acceptable: f64,
    ) -> AdaptiveSearchHistoryRow {
        history_row(
            iteration_idx,
            value,
            vec![trial_map(descriptor, preferred, acceptable)],
        )
    }

    fn rows_from(
        descriptor: &AdaptiveSearchDescriptor,
        trajectory: &[(i64, f64, f64)],
    ) -> Vec<AdaptiveSearchHistoryRow> {
        trajectory
            .iter()
            .enumerate()
            .map(|(index, (value, preferred, acceptable))| {
                row(descriptor, index as u32, *value, *preferred, *acceptable)
            })
            .collect()
    }

    fn replay(
        descriptor: &AdaptiveSearchDescriptor,
        rows: &[AdaptiveSearchHistoryRow],
    ) -> MultiTierExtension {
        multi_tier_extension(descriptor, rows, None).expect("multi-tier extension")
    }

    #[test]
    fn tier_results_replay_the_planner_brackets() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let rows = rows_from(
            &descriptor,
            &[
                (1, -10.0, -20.0),
                (2, -5.0, -10.0),
                (4, -1.0, -2.0),
                (8, 5.0, -1.0),
                (16, 10.0, 3.0),
            ],
        );

        let extension = replay(&descriptor, &rows);
        let preferred = &extension.tier_results[0];
        assert_eq!(preferred["label"], "preferred");
        assert_eq!(preferred["boundary_concurrency"], 4);
        assert_eq!(preferred["bracket_lower"], 4);
        assert_eq!(preferred["bracket_upper"], 8);
        assert_eq!(preferred["convergence_status"], "partial");
        assert_eq!(preferred["convergence_reason"], serde_json::Value::Null);
        assert_eq!(
            preferred["probe_count"], 5,
            "no tier converged, so every probe contributed"
        );
        assert_eq!(
            preferred["binding_constraint"],
            json!({
                "metric_tag": "time_to_first_token",
                "stat": "p95",
                "op": "le",
                "threshold": 200.0,
                "observed": 205.0,
            }),
            "le violations recover observed = violation + threshold"
        );
        assert_eq!(
            preferred["confidence_interval"],
            serde_json::Value::Null,
            "the multi-tier planner runs no replicate budget"
        );
        assert_eq!(
            preferred["boundary_metrics"],
            serde_json::Value::Null,
            "raw summary metrics are not in the durable trial record"
        );
        assert_eq!(preferred["filters"].as_array().unwrap().len(), 1);

        let acceptable = &extension.tier_results[1];
        assert_eq!(acceptable["label"], "acceptable");
        assert_eq!(acceptable["boundary_concurrency"], 8);
        assert_eq!(acceptable["bracket_upper"], 16);
        assert_eq!(acceptable["binding_constraint"]["observed"], 403.0);

        assert_eq!(
            extension.tier_metadata,
            json!({
                "actual_probe_count": 5,
                "tier_evaluation_count": 10,
                "ordering_detected": true,
                "ordering_pairs": [{"strict": "preferred", "lenient": "acceptable"}],
            }),
            "preferred is a strictly harder tier than acceptable"
        );
    }

    /// A converged tier stops absorbing observations. The planner's relative precision
    /// target (`gap / infeasible_min < 5%`) resolves `preferred` at 50 with
    /// `[50, 52]` — `2/52 = 3.85%` — so a later probe at 51 never happens and
    /// the converged tier stops absorbing observations while `acceptable` keeps
    /// probing. This trajectory is exactly what the shim produces for the e2e's
    /// positional TTFT script.
    #[test]
    fn converged_tier_stops_counting_probes_at_relative_precision() {
        let descriptor = descriptor_from_yaml(SHIM_YAML);
        let rows = rows_from(&descriptor, SHIM_TRAJECTORY);

        let extension = replay(&descriptor, &rows);
        let preferred = &extension.tier_results[0];
        assert_eq!(preferred["label"], "preferred");
        assert_eq!(preferred["boundary_concurrency"], 50);
        assert_eq!(preferred["bracket_lower"], 50);
        assert_eq!(
            preferred["bracket_upper"], 52,
            "the tier resolves at [50, 52] without ever probing 51"
        );
        assert_eq!(preferred["convergence_status"], "converged");
        assert_eq!(
            preferred["convergence_reason"],
            "multi_tier_precision_reached"
        );
        assert_eq!(
            preferred["probe_count"], 12,
            "the converged tier skips the final probe"
        );
        assert_eq!(preferred["binding_constraint"]["observed"], 350.0);

        let acceptable = &extension.tier_results[1];
        assert_eq!(acceptable["boundary_concurrency"], 58);
        assert_eq!(acceptable["bracket_upper"], 60);
        assert_eq!(acceptable["convergence_status"], "converged");
        assert_eq!(acceptable["probe_count"], 13);
        assert_eq!(acceptable["binding_constraint"]["observed"], 800.0);

        assert_eq!(
            extension.tier_metadata,
            json!({
                "actual_probe_count": 13,
                "tier_evaluation_count": 25,
                "ordering_detected": true,
                "ordering_pairs": [{"strict": "preferred", "lenient": "acceptable"}],
            }),
            "25 = 12 preferred evaluations + 13 acceptable evaluations"
        );
    }

    /// A feasible verdict above the latched failure point is non-monotonic
    /// evidence: the planner clears the stale `infeasible_min` and
    /// `binding_constraint` and keeps searching. The second row is
    /// deliberately contradictory — the stricter tier passes while the more
    /// lenient one fails at the same concurrency — which is exactly the
    /// evidence that disables the ordering pair (`_mt_check_contradiction`).
    #[test]
    fn inverted_bracket_clears_the_stale_failure_point() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let rows = rows_from(&descriptor, &[(8, 5.0, -20.0), (16, -1.0, 5.0)]);

        let extension = replay(&descriptor, &rows);
        let preferred = &extension.tier_results[0];
        assert_eq!(preferred["boundary_concurrency"], 16);
        assert_eq!(preferred["bracket_lower"], 16);
        assert_eq!(
            preferred["bracket_upper"],
            serde_json::Value::Null,
            "an inverted bracket reports no upper bound"
        );
        assert_eq!(
            preferred["binding_constraint"],
            serde_json::Value::Null,
            "the stale failure point's binding constraint is cleared"
        );
        assert_eq!(preferred["convergence_status"], "partial");
        assert_eq!(preferred["probe_count"], 2);

        let acceptable = &extension.tier_results[1];
        assert_eq!(acceptable["boundary_concurrency"], 16);
        assert_eq!(
            acceptable["bracket_upper"],
            serde_json::Value::Null,
            "the propagated pass meets the latched failure and is cleared"
        );

        assert_eq!(
            extension.tier_metadata["ordering_pairs"],
            serde_json::Value::Null,
            "the contradiction disables the ordering pair"
        );
        assert_eq!(extension.tier_metadata["ordering_detected"], false);
    }

    #[test]
    fn no_pass_in_range_is_a_per_tier_latch() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let rows = rows_from(&descriptor, &[(1, 4.0, 9.0)]);

        let extension = replay(&descriptor, &rows);
        for tier in extension.tier_results.as_array().unwrap() {
            assert_eq!(tier["convergence_status"], "no_pass_in_range");
            assert_eq!(tier["convergence_reason"], "no_pass_in_range");
            assert_eq!(tier["boundary_concurrency"], serde_json::Value::Null);
            assert_eq!(tier["bracket_lower"], serde_json::Value::Null);
            assert_eq!(
                tier["bracket_upper"], 1,
                "the lowest infeasible probe is the upper bound"
            );
            assert_eq!(tier["probe_count"], 1);
        }
        assert_eq!(extension.tier_metadata["tier_evaluation_count"], 2);
    }

    #[test]
    fn tier_blocks_count_a_non_complete_row_as_infeasible() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let mut incomplete = row(&descriptor, 0, 1, -10.0, -20.0);
        // A non-complete row can retain satisfied violation maps, but its absent
        // objective vector still makes the shim score every tier infeasible.
        incomplete.objective_values = None;

        let extension = replay(&descriptor, &[incomplete]);
        for tier in extension.tier_results.as_array().unwrap() {
            assert_eq!(tier["convergence_status"], NO_PASS_IN_RANGE);
            assert_eq!(tier["convergence_reason"], NO_PASS_IN_RANGE);
            assert_eq!(tier["boundary_concurrency"], json!(null));
            assert_eq!(tier["bracket_lower"], json!(null));
            assert_eq!(tier["bracket_upper"], 1);
            assert_eq!(tier["binding_constraint"], json!(null));
            assert_eq!(tier["probe_count"], 1);
        }
        assert_eq!(extension.tier_metadata["tier_evaluation_count"], 2);
    }

    #[test]
    fn no_failure_in_range_is_a_per_tier_latch() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let rows = rows_from(&descriptor, &[(512, -10.0, -20.0)]);

        let extension = replay(&descriptor, &rows);
        for tier in extension.tier_results.as_array().unwrap() {
            assert_eq!(tier["convergence_status"], "no_failure_in_range");
            assert_eq!(tier["convergence_reason"], "no_failure_in_range");
            assert_eq!(tier["boundary_concurrency"], 512);
            assert_eq!(tier["bracket_lower"], 512);
            assert_eq!(tier["bracket_upper"], serde_json::Value::Null);
        }
    }

    #[test]
    fn terminal_ask_latches_the_unbounded_lenient_tier_only_after_completion() {
        let yaml = SHIM_YAML
            .replace("hi: 64", "hi: 4")
            .replace("threshold: 250.0", "threshold: 100.0")
            .replace("threshold: 450.0", "threshold: 200.0");
        let descriptor = descriptor_from_yaml(&yaml);
        // The real helper asks [1, 2, 4, 3] for TTFT = 40 * concurrency.
        let rows = rows_from(
            &descriptor,
            &[
                (1, -60.0, -160.0),
                (2, -20.0, -120.0),
                (4, 60.0, -40.0),
                (3, 20.0, -80.0),
            ],
        );
        for reason in [
            None,
            Some("max_iterations"),
            Some("cancelled"),
            Some("aborted"),
        ] {
            let payload =
                crate::sweep::search_history::search_history_payload(&descriptor, &rows, reason);
            let lenient = &payload["tier_results"][1];
            assert_eq!(lenient["convergence_status"], "partial", "{reason:?}");
            assert_eq!(lenient["convergence_reason"], json!(null));
            assert_eq!(lenient["probe_count"], 4);
        }
        let payload = crate::sweep::search_history::search_history_payload(
            &descriptor,
            &rows,
            Some("multi_tier_all_converged"),
        );
        let strict = &payload["tier_results"][0];
        assert_eq!(strict["boundary_concurrency"], 2);
        assert_eq!(strict["bracket_upper"], 3);
        assert_eq!(strict["convergence_reason"], PRECISION_REACHED);
        let lenient = &payload["tier_results"][1];
        assert_eq!(lenient["boundary_concurrency"], 4);
        assert_eq!(lenient["bracket_upper"], json!(null));
        assert_eq!(lenient["convergence_status"], NO_FAILURE_IN_RANGE);
        assert_eq!(lenient["convergence_reason"], NO_FAILURE_IN_RANGE);
        assert_eq!(lenient["probe_count"], 4, "an ask is not an evaluation");
        assert_eq!(payload["tier_metadata"]["tier_evaluation_count"], 8);

        // The allocator still has [2, 4] after three rows. Do not scan the
        // lenient tier's missing bound before that bracket is resolved.
        let prefix =
            multi_tier_extension(&descriptor, &rows[..3], Some("multi_tier_all_converged"))
                .unwrap();
        assert_eq!(prefix.tier_results[1]["convergence_status"], "partial");
    }

    #[test]
    fn inter_row_ask_latches_before_the_next_recorded_probe() {
        let descriptor = descriptor_from_yaml(THREE_METRIC_YAML);
        // y fails at 48 before passing at 56; z resolves [52, 54] on row 12.
        // Only the ask replay before row 13 can latch x at the saturated domain
        // end, leaving x and z at 12 probes while y absorbs all 13 rows.
        let trajectory = [
            (1, -1.0, -1.0, -1.0),
            (2, -1.0, -1.0, -1.0),
            (4, -1.0, -1.0, -1.0),
            (8, -1.0, -1.0, -1.0),
            (16, -1.0, -1.0, -1.0),
            (32, -1.0, -1.0, -1.0),
            (64, -1.0, 1.0, 1.0),
            (48, -1.0, 1.0, -1.0),
            (40, -1.0, -1.0, -1.0),
            (56, -1.0, -1.0, 1.0),
            (52, -1.0, -1.0, -1.0),
            (54, -1.0, -1.0, 1.0),
            (64, -1.0, 1.0, 1.0),
        ];
        let rows: Vec<AdaptiveSearchHistoryRow> = trajectory
            .into_iter()
            .enumerate()
            .map(|(index, (value, x, y, z))| {
                history_row(
                    index as u32,
                    value,
                    vec![BTreeMap::from([
                        (tier_key(&descriptor, "x"), Some(x)),
                        (tier_key(&descriptor, "y"), Some(y)),
                        (tier_key(&descriptor, "z"), Some(z)),
                    ])],
                )
            })
            .collect();

        let extension = multi_tier_extension(&descriptor, &rows, Some("max_iterations"))
            .expect("multi-tier extension");
        let x = &extension.tier_results[0];
        assert_eq!(x["convergence_status"], NO_FAILURE_IN_RANGE);
        assert_eq!(x["convergence_reason"], NO_FAILURE_IN_RANGE);
        assert_eq!(x["boundary_concurrency"], 64);
        assert_eq!(x["bracket_upper"], json!(null));
        assert_eq!(
            x["probe_count"], 12,
            "the inter-row ask latches x before row 13; without it x is partial with 13 probes"
        );

        let y = &extension.tier_results[1];
        assert_eq!(y["convergence_status"], "partial");
        assert_eq!(y["boundary_concurrency"], 56);
        assert_eq!(y["bracket_upper"], 64);
        assert_eq!(y["probe_count"], 13);

        let z = &extension.tier_results[2];
        assert_eq!(z["convergence_status"], "converged");
        assert_eq!(z["convergence_reason"], PRECISION_REACHED);
        assert_eq!(z["boundary_concurrency"], 52);
        assert_eq!(z["bracket_upper"], 54);
        assert_eq!(z["probe_count"], 12);

        assert_eq!(
            extension.tier_metadata,
            json!({
                "actual_probe_count": 13,
                "tier_evaluation_count": 37,
                "ordering_detected": false,
                "ordering_pairs": null,
            }),
            "37 = 12 x evaluations + 13 y evaluations + 12 z evaluations"
        );
    }

    #[test]
    fn ask_latches_stop_at_the_first_missing_bound_candidate() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let mut tiers = tier_brackets(&descriptor, &descriptor.init.observation_schema).unwrap();
        tiers[0].infeasible_min = Some(4);
        tiers[1].feasible_max = Some(512);
        replay_ask_latches(&mut tiers, Phase::Bisect, 1, 512);
        assert!(!tiers[1].converged, "the stricter tier can still ask at 2");
        tiers[0].converged = true;
        replay_ask_latches(&mut tiers, Phase::Bisect, 1, 512);
        assert_eq!(tiers[1].convergence_reason, Some(NO_FAILURE_IN_RANGE));
    }

    #[test]
    fn all_pass_at_the_saturated_domain_end_latches() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let mut tiers = tier_brackets(&descriptor, &descriptor.init.observation_schema).unwrap();
        handle_all_pass(&mut tiers, i64::MAX - 1, i64::MAX);
        assert!(tiers.iter().all(|tier| !tier.converged));
        handle_all_pass(&mut tiers, i64::MAX, i64::MAX);
        assert!(
            tiers
                .iter()
                .all(|tier| tier.convergence_reason == Some(NO_FAILURE_IN_RANGE))
        );
    }

    /// A tier-less `outcome:` constraint is a BO scoring gate, not an SLA
    /// filter: it must not move a tier's bracket even when it fails.
    #[test]
    fn outcome_constraints_are_not_tier_filters() {
        let descriptor = descriptor_from_yaml(OUTCOME_YAML);
        assert!(
            descriptor
                .init
                .observation_schema
                .constraints
                .iter()
                .any(|constraint| constraint.key.starts_with("outcome:")),
            "the descriptor carries the outcome gate"
        );
        let outcome_key = descriptor
            .init
            .observation_schema
            .constraints
            .iter()
            .find(|constraint| constraint.key.starts_with("outcome:"))
            .unwrap()
            .key
            .clone();
        // Every trial fails the outcome gate while both SLA tiers pass.
        let rows: Vec<AdaptiveSearchHistoryRow> = [(0, 1), (1, 2)]
            .iter()
            .map(|(index, value)| {
                let mut violations = trial_map(&descriptor, -10.0, -20.0);
                violations.insert(outcome_key.clone(), Some(5.0));
                history_row(*index, *value, vec![violations])
            })
            .collect();

        let extension = replay(&descriptor, &rows);
        for tier in extension.tier_results.as_array().unwrap() {
            assert_eq!(
                tier["boundary_concurrency"], 2,
                "the failing outcome gate does not make the tier infeasible: {tier}"
            );
            assert_eq!(tier["convergence_status"], "partial");
            let filters = tier["filters"].as_array().unwrap();
            assert_eq!(filters.len(), 1, "only the tier's own filter is applied");
            assert!(
                filters
                    .iter()
                    .all(|filter| filter["metric_tag"] != "request_error_rate"),
                "the outcome gate is excluded from the tier filter list"
            );
        }
    }

    /// The sampler's positive pooled violation does not erase a passing
    /// trial: the helper and the reporting replay both use ANY-trial scoring.
    #[test]
    fn mixed_trial_value_uses_the_helpers_any_trial_verdict() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let rows = vec![
            row(&descriptor, 0, 1, -10.0, -110.0),
            history_row(
                1,
                2,
                vec![
                    trial_map(&descriptor, -1.0, -101.0),
                    trial_map(&descriptor, 3.0, -97.0),
                ],
            ),
        ];
        let extension = replay(&descriptor, &rows);
        assert_eq!(extension.tier_results[0]["boundary_concurrency"], 2);
        assert!(extension.tier_results[0]["binding_constraint"].is_null());
        let passing_rows = vec![
            row(&descriptor, 0, 1, -10.0, -110.0),
            row(&descriptor, 1, 2, -1.0, -101.0),
        ];
        let passing = replay(&descriptor, &passing_rows);
        assert_eq!(extension.tier_results, passing.tier_results);
        assert_eq!(extension.tier_metadata, passing.tier_metadata);
        let pooled_rows = vec![
            row(&descriptor, 0, 1, -10.0, -110.0),
            row(&descriptor, 1, 2, 1.0, -99.0),
        ];
        assert_eq!(
            replay(&descriptor, &pooled_rows).tier_results[0]["boundary_concurrency"],
            1
        );
    }

    #[test]
    fn complementary_trials_fail_all_filters_and_keep_pooled_binding_diagnostics() {
        let yaml = TIERED_YAML.replace(
            "threshold: 200.0}]}",
            "threshold: 200.0}, {metric_tag: request_latency, stat: p95, op: le, threshold: 300.0}]}",
        );
        let descriptor = descriptor_from_yaml(&yaml);
        let filters = descriptor
            .init
            .observation_schema
            .constraints
            .iter()
            .filter(|constraint| constraint.tier.as_deref() == Some("preferred"))
            .collect::<Vec<_>>();
        assert_eq!(filters.len(), 2);
        let trial = |first: f64, second: f64| {
            let mut map = descriptor
                .init
                .observation_schema
                .constraints
                .iter()
                .map(|constraint| (constraint.key.clone(), Some(-10.0)))
                .collect::<BTreeMap<_, _>>();
            map.insert(filters[0].key.clone(), Some(first));
            map.insert(filters[1].key.clone(), Some(second));
            map
        };
        let rows = vec![history_row(0, 1, vec![trial(-1.0, 3.0), trial(3.0, -1.0)])];
        let extension = replay(&descriptor, &rows);
        let preferred = &extension.tier_results[0];
        assert!(
            preferred["boundary_concurrency"].is_null(),
            "no single trial passes both filters"
        );
        assert_eq!(preferred["bracket_upper"], 1);
        assert_eq!(
            preferred["binding_constraint"]["metric_tag"],
            "time_to_first_token"
        );
        assert_eq!(
            preferred["binding_constraint"]["observed"], 201.0,
            "the first binding filter retains its pooled +1 violation"
        );
    }

    #[test]
    fn unknown_child_violation_does_not_erase_a_passing_sibling() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let mut unknown = trial_map(&descriptor, -1.0, -10.0);
        unknown.insert(tier_key(&descriptor, "preferred"), None);
        let rows = vec![history_row(
            0,
            1,
            vec![trial_map(&descriptor, -1.0, -10.0), unknown.clone()],
        )];
        let extension = replay(&descriptor, &rows);
        assert_eq!(extension.tier_results[0]["boundary_concurrency"], 1);
        assert!(extension.tier_results[0]["bracket_upper"].is_null());
        // Unknown still cannot pass on its own; no missing observation is
        // silently dropped or converted into a feasible value.
        let unknown_only = replay(&descriptor, &[history_row(0, 1, vec![unknown])]);
        assert!(unknown_only.tier_results[0]["boundary_concurrency"].is_null());
        assert_eq!(unknown_only.tier_results[0]["bracket_upper"], 1);
        assert!(unknown_only.tier_results[0]["binding_constraint"]["observed"].is_null());
        assert_eq!(extension.tier_results[1]["boundary_concurrency"], 1);
    }

    #[test]
    fn tier_blocks_are_absent_for_a_single_tier_search() {
        let single = descriptor_from_yaml(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: bayesian\n  maxIterations: 4\n  nInitialPoints: 1\n  searchSpace:\n    - {path: phases.profiling.concurrency, lo: 1, hi: 16, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n  slaFilters:\n    - {metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}\n",
        );
        assert_eq!(single.init.planner, "optuna");
        assert!(multi_tier_extension(&single, &[], None).is_none());
    }

    #[test]
    fn payload_carries_the_tier_extension_only_for_multi_tier() {
        let descriptor = descriptor_from_yaml(TIERED_YAML);
        let rows = rows_from(&descriptor, &[(4, -10.0, -20.0)]);
        let payload =
            crate::sweep::search_history::search_history_payload(&descriptor, &rows, None);
        assert!(payload["tier_results"].is_array());
        assert!(payload["tier_metadata"].is_object());
        assert!(payload["config"]["tiers"].is_array());

        let single = descriptor_from_yaml(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: adaptive_search\n  planner: bayesian\n  maxIterations: 4\n  nInitialPoints: 1\n  searchSpace:\n    - {path: phases.profiling.concurrency, lo: 1, hi: 16, kind: int}\n  objectives:\n    - {metric: output_token_throughput, direction: maximize}\n",
        );
        let payload = crate::sweep::search_history::search_history_payload(&single, &[], None);
        assert!(payload.get("tier_results").is_none());
        assert!(payload.get("tier_metadata").is_none());
    }
}
