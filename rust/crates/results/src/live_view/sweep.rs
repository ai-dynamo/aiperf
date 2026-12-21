// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep view state: the cell/trial lifecycle a sweep renderer consumes.
//!
//! A sweep's truth lives in the controller: it admits children, requests
//! cancellations, and confirms terminals. This module is the renderer-neutral
//! projection of what the controller actually observed, and it is deliberately
//! conservative about the gap between "we asked" and "it happened":
//!
//! - A cancellation request is not a cancellation. Until the controller
//!   confirms a terminal, the trial stays `CancelRequested`.
//! - A terminal is confirmed once. A repeated terminal for the same child —
//!   the same fact, or a contradiction — does not re-decide it, so the row's
//!   outcome and the cell's counters can never disagree.
//! - A state the projection cannot classify is `Unknown`, never guessed into
//!   a neighbouring state.
//! - Timestamps come from the producer. A trial whose start was not observed
//!   has no start; the projection never synthesizes one from its own clock.
//! - Authoritative cell statistics are computed only from confirmed-terminal
//!   trials and are kept separate from provisional in-flight values, so a
//!   half-finished cell is never presented as a measured result.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::live_view::cursor::UpstreamCoverage;
use crate::live_view::identity::LiveIdentity;
use crate::live_view::value::{
    DecimalI64, DecimalU64, finite_observation, serialize_finite, serialize_finite_map,
    serialize_finite_number,
};

/// The sweep lifecycle as the controller reports it.
///
/// A sweep is not one benchmark, so its phase is its own vocabulary rather
/// than a run's. `PartiallyFailed` is distinct from `Failed`: a sweep that
/// finished with some variations failed did complete, and presenting it as a
/// failure would misstate the surviving data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepPhase {
    /// Declared, not started.
    Pending,
    /// Trials are being admitted and executed.
    Running,
    /// Every trial is terminal; aggregates are being assembled.
    Aggregating,
    /// Finished successfully.
    Succeeded,
    /// Failed before completing.
    Failed,
    /// Finished, with some variations failed.
    PartiallyFailed,
    /// Cancelled before completing.
    Cancelled,
    /// Finished and archived.
    Archived,
    /// A phase this projection cannot classify.
    Unknown,
}

/// Which store a sweep's facts were read from.
///
/// This is a cluster concept: it distinguishes a live custom resource from a
/// persisted archive. A local sweep has exactly one source and leaves it
/// absent rather than inventing a provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepSource {
    /// The live custom resource.
    Live,
    /// A persisted archive.
    Archived,
    /// Both, merged.
    Both,
}

/// Sweep-level identity and lifecycle facts.
///
/// `sweep_id` is the host's own opaque identity for the sweep — never a
/// Kubernetes namespace/name pair, and never a mutable name reused as an
/// incarnation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepMeta {
    /// The host's opaque sweep identity.
    pub sweep_id: String,
    /// Model under test, when the sweep declares one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Observed lifecycle phase.
    pub phase: SweepPhase,
    /// Producer-observed start; absent when the host never saw one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at_ns: Option<DecimalI64>,
    /// Producer-observed finish; absent when the host never saw one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at_ns: Option<DecimalI64>,
    /// Which store the facts came from; absent for a single-source local sweep.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<SweepSource>,
    /// Variations the plan declares, when it declares a count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_variations: Option<u32>,
    /// Runs the plan declares across every variation, when it declares one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runs_planned: Option<u32>,
}

impl SweepMeta {
    /// Identity and phase for `sweep_id`, before anything else is observed.
    #[must_use]
    pub fn new(sweep_id: String) -> Self {
        Self {
            sweep_id,
            model: None,
            phase: SweepPhase::Pending,
            started_at_ns: None,
            finished_at_ns: None,
            source: None,
            total_variations: None,
            runs_planned: None,
        }
    }
}

/// Which direction of a metric is better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveDirection {
    /// Larger is better.
    Higher,
    /// Smaller is better.
    Lower,
}

/// One optimization objective the sweep declares.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    /// Metric tag.
    pub tag: String,
    /// Which statistic of that metric the objective scores.
    pub stat: String,
    /// Which direction is better.
    pub direction: ObjectiveDirection,
}

/// One service-level filter the sweep declares.
///
/// The threshold is a declared policy value, not a measurement: a filter is
/// never satisfied by a value the projection derived.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlaFilter {
    /// Metric tag.
    pub tag: String,
    /// Which statistic the filter constrains.
    pub stat: String,
    /// Comparison operator as the plan spells it (`lt`, `le`, `gt`, `ge`).
    pub op: String,
    /// The declared threshold.
    #[serde(serialize_with = "serialize_finite_number")]
    pub threshold: f64,
}

/// The sweep's declared spec facts.
///
/// These come from the plan the host authored, so they are available before
/// any trial runs — unlike measured values, which arrive with observations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepSpec {
    /// Sweep kind as the plan declares it (`grid`, `adaptive_search`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep_type: Option<String>,
    /// Optimization objectives, in the plan's order.
    pub objectives: Vec<Objective>,
    /// Service-level filters, in the plan's order.
    pub sla_filters: Vec<SlaFilter>,
    /// Why the search stopped, when the plan declares a stop policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_kind: Option<String>,
}

/// One trial the planner recommends.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BestTrial {
    /// Iteration the planner proposed this trial in.
    pub iteration: u32,
    /// Swept parameter values.
    pub values: BTreeMap<String, String>,
    /// Objective values the trial achieved, keyed by metric tag.
    #[serde(serialize_with = "serialize_finite_map")]
    pub objectives: BTreeMap<String, f64>,
    /// Whether the trial satisfied every declared filter; absent when the
    /// planner did not state it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feasible: Option<bool>,
    /// How many trials satisfied the filters, when the planner counted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feasible_count: Option<u32>,
}

/// The boundary an SLA-constrained search found.
///
/// Every field records what the planner observed at the boundary; none of them
/// is inferred from the sweep's own trial rows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundarySummary {
    /// The swept dimension the boundary was found along.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swept_dim_path: Option<String>,
    /// Highest value still feasible.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub feasible_max: Option<f64>,
    /// Lowest value already infeasible.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub infeasible_min: Option<f64>,
    /// The boundary kind as the planner names it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary_type: Option<String>,
    /// The constraint that bound at the boundary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding_constraint: Option<String>,
}

/// The host's own observed best trial by the declared objective.
///
/// This is a measured fact over the trials the host drove, present exactly
/// when the producer published one — DISTINCT from the planner's
/// recommendation ([`PlannerVerdict::best_trials`]), which a host-derived
/// value never fills. A renderer presents it as "best observed", never as
/// the planner's pick, and never synthesizes one from trial rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostObservedBest {
    /// Swept parameter values (the redacted public projection), keyed by
    /// parameter name.
    pub values: BTreeMap<String, String>,
    /// The declared objective values the trial achieved, keyed
    /// `<metric>.<stat>`.
    #[serde(serialize_with = "serialize_finite_map")]
    pub objectives: BTreeMap<String, f64>,
}

/// The planner's verdict over a finished or in-progress search.
///
/// This is artifact-derived planner state, not a measurement: it is present
/// exactly when the producer has a planner verdict to publish, and absent
/// otherwise. A renderer must never synthesize a winner from trial rows and
/// present it as the planner's recommendation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerVerdict {
    /// Recommended trials, best first.
    pub best_trials: Vec<BestTrial>,
    /// Whether the planner truncated its recommendation list.
    pub best_trials_truncated: bool,
    /// How many filters the planner evaluated against.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sla_filter_count: Option<u32>,
    /// Why the search stopped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_kind: Option<String>,
    /// Why the planner judged the search converged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub convergence_reason: Option<String>,
    /// Iterations the planner ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iteration_count: Option<u32>,
    /// The boundary summary, when the search was filter-constrained.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary: Option<BoundarySummary>,
}

/// What the controller has actually observed about one trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepRunState {
    /// Declared by the plan, not yet admitted.
    Planned,
    /// Admitted by the scheduler; execution may not have started.
    Admitted,
    /// Executing warmup traffic.
    Profiling,
    /// Executing profiling traffic and processing records.
    Processing,
    /// Executing, with no finer distinction observed.
    Executing,
    /// A cancellation was requested; no terminal is confirmed yet.
    CancelRequested,
    /// The controller confirmed a terminal state.
    Terminal,
    /// A state this projection cannot classify.
    Unknown,
}

/// A confirmed terminal outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepRunOutcome {
    /// Completed with a summary.
    Succeeded,
    /// Failed.
    Failed,
    /// Cancelled.
    Cancelled,
}

/// One sweep trial, keyed by the controller's own child identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepRunRow {
    /// Child identity (the controller's own name for the trial).
    pub id: String,
    /// Cell index this trial belongs to.
    pub cell_index: u32,
    /// Zero-based trial number within the cell.
    pub trial: u32,
    /// Observed lifecycle state.
    pub state: SweepRunState,
    /// Confirmed outcome; present exactly when `state` is `terminal`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<SweepRunOutcome>,
    /// Producer-observed start; absent when the controller never saw one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at_ns: Option<DecimalI64>,
    /// Producer-observed end; absent when the controller never saw one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at_ns: Option<DecimalI64>,
    /// Headline statistics the trial published, keyed by metric tag.
    #[serde(serialize_with = "serialize_finite_map")]
    pub headline: BTreeMap<String, f64>,
    /// Terminal confirmed but its summary has not arrived yet. The trial is
    /// finished; its numbers are simply not in yet.
    pub summary_pending: bool,
    /// Progress the child run reported, when it reported one. Absent is not
    /// zero: a trial whose progress was never observed has no progress.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub progress_percent: Option<f64>,
    /// Workers the child run reported ready, when it reported a count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workers_ready: Option<u32>,
    /// Workers the child run planned, when it reported a count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workers_total: Option<u32>,
    /// Model the child run reported, when it differs from the sweep's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// One headline statistic for a cell.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellStat {
    /// The value: a single trial's figure, or the mean across trials.
    #[serde(serialize_with = "serialize_finite_number")]
    pub value: f64,
    /// Coefficient of variation across trials, when more than one contributed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub cv: Option<f64>,
    /// Standard deviation across trials, when more than one contributed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub std: Option<f64>,
    /// Trials that contributed to this statistic.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
}

/// One sweep cell (variation), keyed by its plan index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellRow {
    /// Plan index of the cell.
    pub index: u32,
    /// Display label (`concurrency=8`).
    pub label: String,
    /// Swept parameter values, keyed by parameter name.
    pub values: BTreeMap<String, String>,
    /// Trials the plan declares for this cell.
    pub trials_planned: u32,
    /// Trials confirmed successful.
    pub trials_completed: u32,
    /// Trials confirmed failed.
    pub trials_failed: u32,
    /// Trials confirmed cancelled. Kept apart from `trials_failed`: a
    /// cancellation the operator requested is not a failure of the sweep.
    pub trials_cancelled: u32,
    /// Statistics over confirmed-terminal trials only.
    pub authoritative: BTreeMap<String, CellStat>,
    /// Statistics over trials still in flight, kept separate from the above.
    pub provisional: BTreeMap<String, CellStat>,
    /// The controller stopped this cell before its trial ceiling.
    pub converged: bool,
}

/// The complete semantic state of one observed sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepView {
    /// The projection this view belongs to.
    pub identity: LiveIdentity,
    /// Sweep identity and lifecycle facts.
    pub meta: SweepMeta,
    /// The sweep's declared spec facts.
    pub spec: SweepSpec,
    /// The planner's verdict, present exactly when the producer published one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict: Option<PlannerVerdict>,
    /// The host's own observed best trial by the declared objective, present
    /// exactly when the producer published one — a measured fact, distinct
    /// from the planner's recommendation in `verdict`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_observed_best: Option<HostObservedBest>,
    /// Swept parameter names, in plan order.
    pub params: Vec<String>,
    /// Cells keyed by decimal plan index.
    pub cells: BTreeMap<String, CellRow>,
    /// Trials keyed by child identity.
    pub trials: BTreeMap<String, SweepRunRow>,
    /// Trial ordering the plan declares (`repeated` or `independent`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub order: Option<String>,
    /// Trials per cell the plan declares.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trials_per_cell: Option<u32>,
    /// Whether the controller declared the sweep finished.
    pub finished: bool,
    /// The host-owned cooldown currently in force, in seconds.
    ///
    /// Present exactly while a cooldown is running. A host that never declares
    /// one leaves it absent, and a renderer must not infer a global cooldown
    /// from other trials still executing.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub cooldown_seconds: Option<f64>,
    /// What the projection has observed upstream.
    pub coverage: UpstreamCoverage,
    /// The projection revision this view is at.
    pub revision: DecimalU64,
}

impl SweepView {
    /// A fresh, empty sweep view for `identity` at revision zero.
    ///
    /// The sweep's own identity is the projection's identity: a sweep is not
    /// one benchmark, so it never borrows a run's `benchmark_id`.
    #[must_use]
    pub fn new(identity: LiveIdentity) -> Self {
        let sweep_id = identity.id.clone();
        Self {
            identity,
            meta: SweepMeta::new(sweep_id),
            spec: SweepSpec::default(),
            verdict: None,
            host_observed_best: None,
            params: Vec::new(),
            cells: BTreeMap::new(),
            trials: BTreeMap::new(),
            order: None,
            trials_per_cell: None,
            finished: false,
            cooldown_seconds: None,
            coverage: UpstreamCoverage::default(),
            revision: DecimalU64(0),
        }
    }

    /// Trials the projection knows about in `state`.
    #[must_use]
    pub fn trials_in_state(&self, state: SweepRunState) -> usize {
        self.trials
            .values()
            .filter(|trial| trial.state == state)
            .count()
    }

    /// Whether every known trial has reached a confirmed terminal.
    ///
    /// A sweep with no known trials is not complete: absence of observation is
    /// not evidence of completion.
    #[must_use]
    pub fn all_trials_terminal(&self) -> bool {
        !self.trials.is_empty()
            && self
                .trials
                .values()
                .all(|trial| trial.state == SweepRunState::Terminal)
    }
}

/// One observation the controller publishes about a sweep.
///
/// The producer is the controller: it admits children, requests cancellations,
/// and confirms terminals. Nothing here lets a renderer schedule, retry, or
/// decide convergence.
#[derive(Clone, Debug, PartialEq)]
pub enum SweepObservation {
    /// Sweep-level identity and lifecycle facts.
    Meta {
        /// The facts.
        meta: Box<SweepMeta>,
    },
    /// The sweep's declared spec facts.
    Spec {
        /// The facts.
        spec: Box<SweepSpec>,
    },
    /// The planner published its verdict.
    Verdict {
        /// The verdict.
        verdict: Box<PlannerVerdict>,
    },
    /// The host published its own observed best trial — a measured fact,
    /// never a planner recommendation.
    HostObservedBest {
        /// The observed best.
        best: Box<HostObservedBest>,
    },
    /// The plan: swept parameters, ordering, and trials per cell.
    Plan {
        /// Swept parameter names, in plan order.
        params: Vec<String>,
        /// Trial ordering the plan declares.
        order: Option<String>,
        /// Trials per cell the plan declares.
        trials_per_cell: Option<u32>,
    },
    /// A cell (variation) exists.
    Cell {
        /// Plan index.
        index: u32,
        /// Display label.
        label: String,
        /// Swept parameter values.
        values: BTreeMap<String, String>,
        /// Trials the plan declares for this cell.
        trials_planned: u32,
    },
    /// A trial was admitted by the scheduler.
    ///
    /// An admission is not a start: the scheduler admitting a trial says only
    /// that it may now execute, so this carries no instant. A start is its own
    /// observation ([`Self::TrialExecuting`]), and the wire contract refuses an
    /// admitted disposition that carries one.
    TrialAdmitted {
        /// Child identity.
        id: String,
        /// Cell index.
        cell_index: u32,
        /// Zero-based trial number.
        trial: u32,
    },
    /// A trial began executing.
    TrialExecuting {
        /// Child identity.
        id: String,
        /// Producer-observed start, when the controller has one.
        started_at_ns: Option<i64>,
    },
    /// A cancellation was requested for a trial. Not a terminal.
    TrialCancelRequested {
        /// Child identity.
        id: String,
    },
    /// The controller confirmed a terminal for a trial.
    ///
    /// The terminal names the cell its child belongs to, exactly as an
    /// admission does. A terminal whose cell the projection has not seen is
    /// not reducible without inventing a coordinate, so the producer reports
    /// it as a counted gap instead of emitting this observation.
    TrialTerminal {
        /// Child identity.
        id: String,
        /// Cell index the child belongs to.
        cell_index: u32,
        /// Zero-based trial number within the cell.
        trial: u32,
        /// The confirmed outcome.
        outcome: SweepRunOutcome,
        /// Producer-observed end, when the controller has one.
        ended_at_ns: Option<i64>,
    },
    /// A trial published its headline statistics.
    TrialHeadline {
        /// Child identity.
        id: String,
        /// Metric tag to value.
        values: BTreeMap<String, f64>,
    },
    /// A trial's child run reported its progress.
    TrialProgress {
        /// Child identity.
        id: String,
        /// Progress percentage the child reported.
        progress_percent: f64,
    },
    /// A trial's child run reported its execution vitals.
    TrialVitals {
        /// Child identity.
        id: String,
        /// Workers the child reported ready.
        workers_ready: Option<u32>,
        /// Workers the child planned.
        workers_total: Option<u32>,
        /// Model the child reported.
        model: Option<String>,
    },
    /// The controller stopped a cell before its trial ceiling.
    CellConverged {
        /// Plan index.
        index: u32,
    },
    /// The host entered a cooldown before its next trial.
    ///
    /// Host-owned and scoped: a host that cools down between its own trials
    /// says so, and a renderer must never infer a global cooldown from other
    /// trials still executing elsewhere.
    Cooldown {
        /// The cooldown the host declared, in seconds.
        seconds: f64,
    },
    /// The host left its cooldown and may admit the next trial.
    CooldownEnded,
    /// The controller declared the sweep finished.
    Finished,
}

/// Folds sweep observations into one [`SweepView`].
pub struct SweepReducer {
    view: SweepView,
    /// Trial identities per cell index, ascending by identity — the same order
    /// `view.trials` iterates in. A cell's statistics are rebuilt from this
    /// index rather than from every trial in the sweep, so an observation that
    /// touches one trial costs that cell's width, not the sweep's.
    ///
    /// A trial's cell is fixed when its row is created and never moves, so the
    /// index cannot drift from `view.trials`.
    cell_trials: BTreeMap<u32, BTreeSet<String>>,
}

impl SweepReducer {
    /// A reducer for `identity`.
    #[must_use]
    pub fn new(identity: LiveIdentity) -> Self {
        Self {
            view: SweepView::new(identity),
            cell_trials: BTreeMap::new(),
        }
    }

    /// The current view.
    #[must_use]
    pub fn view(&self) -> &SweepView {
        &self.view
    }

    /// The current view, mutably.
    ///
    /// A projection that must stamp a fact the observation vocabulary cannot
    /// express edits the folded view in place here instead of cloning it. The
    /// reducer's own revision bookkeeping stays with [`Self::apply`]; a caller
    /// that changes the view through this accessor owns that decision.
    pub fn view_mut(&mut self) -> &mut SweepView {
        &mut self.view
    }

    /// The projection revision (the browser's cursor).
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.view.revision.get()
    }

    /// Applies one observation.
    ///
    /// An admission or a terminal for a child the projection never saw is
    /// created rather than dropped: both name the cell their child belongs to,
    /// so the row has a real coordinate and inventing an admission for it would
    /// be worse than recording what the controller actually said. A fact that
    /// carries no coordinate — a terminal whose cell frame never arrived — is
    /// not reducible without inventing one, so the producer reports it as a
    /// counted gap instead of emitting it here. Observations that only update a
    /// row already in hand (an execution start, a headline, progress) leave an
    /// unknown child alone rather than creating a row with no cell.
    ///
    /// Cell statistics are rebuilt only for observations that can change them:
    /// a cell row appearing, a trial reaching a terminal, or a trial's headline
    /// arriving. Every other observation — progress, vitals, cooldown, plan and
    /// meta facts — leaves the aggregates untouched, so rebuilding them would
    /// recompute the same numbers from every trial in the sweep and spend the
    /// sweep's own width doing it.
    pub fn apply(&mut self, observation: &SweepObservation) {
        let mut dirty: Option<u32> = None;
        match observation {
            SweepObservation::Meta { meta } => {
                // The sweep's own identity is the projection's; a producer that
                // names a different sweep is describing a different projection.
                let mut next = (**meta).clone();
                next.sweep_id = self.view.meta.sweep_id.clone();
                self.view.meta = next;
            }
            SweepObservation::Spec { spec } => {
                let mut next = (**spec).clone();
                next.sla_filters
                    .retain(|filter| filter.threshold.is_finite());
                self.view.spec = next;
            }
            SweepObservation::Verdict { verdict } => {
                let mut next = (**verdict).clone();
                for trial in &mut next.best_trials {
                    trial.objectives.retain(|_, value| value.is_finite());
                }
                if let Some(boundary) = &mut next.boundary {
                    boundary.feasible_max = finite_observation(boundary.feasible_max);
                    boundary.infeasible_min = finite_observation(boundary.infeasible_min);
                }
                self.view.verdict = Some(next);
            }
            SweepObservation::HostObservedBest { best } => {
                let mut next = (**best).clone();
                next.objectives.retain(|_, value| value.is_finite());
                self.view.host_observed_best = Some(next);
            }
            SweepObservation::Plan {
                params,
                order,
                trials_per_cell,
            } => {
                self.view.params = params.clone();
                self.view.order = order.clone();
                self.view.trials_per_cell = *trials_per_cell;
            }
            SweepObservation::Cell {
                index,
                label,
                values,
                trials_planned,
            } => {
                let row = self
                    .view
                    .cells
                    .entry(index.to_string())
                    .or_insert_with(|| CellRow {
                        index: *index,
                        label: label.clone(),
                        values: values.clone(),
                        trials_planned: *trials_planned,
                        trials_completed: 0,
                        trials_failed: 0,
                        trials_cancelled: 0,
                        authoritative: BTreeMap::new(),
                        provisional: BTreeMap::new(),
                        converged: false,
                    });
                row.label = label.clone();
                row.values = values.clone();
                row.trials_planned = *trials_planned;
                // A cell row can appear after trials that already name it, so
                // its statistics are rebuilt here — from scratch, exactly as a
                // full recompute would.
                dirty = Some(*index);
            }
            SweepObservation::TrialAdmitted {
                id,
                cell_index,
                trial,
            } => {
                let row = self.trial(id, *cell_index, *trial);
                if row.state == SweepRunState::Planned {
                    row.state = SweepRunState::Admitted;
                }
                // The row's start slot is left untouched: an admission is not a
                // start, and writing an admission instant here would consume the
                // row's one start slot, so the execution start the producer
                // later reports would be discarded - the view would carry a
                // start that was never observed as one.
            }
            SweepObservation::TrialExecuting { id, started_at_ns } => {
                if let Some(row) = self.view.trials.get_mut(id) {
                    // A terminal is never reopened by a late executing report.
                    if row.state != SweepRunState::Terminal {
                        row.state = SweepRunState::Executing;
                    }
                    if row.started_at_ns.is_none() {
                        row.started_at_ns = started_at_ns.map(DecimalI64);
                    }
                }
            }
            SweepObservation::TrialCancelRequested { id } => {
                if let Some(row) = self.view.trials.get_mut(id)
                    && row.state != SweepRunState::Terminal
                {
                    row.state = SweepRunState::CancelRequested;
                }
            }
            SweepObservation::TrialTerminal {
                id,
                cell_index,
                trial,
                outcome,
                ended_at_ns,
            } => {
                // The terminal names the cell its child belongs to, so the row
                // is placed where the child actually ran. Defaulting an unknown
                // coordinate to zero would credit cell 0 with a trial it never
                // ran — and, because the row's headline pools into whatever cell
                // the row names, would also fold that trial's measurements into
                // cell 0's statistics. A terminal the producer cannot place is a
                // counted gap instead, never a cell-0 row.
                let row = self.trial(id, *cell_index, *trial);
                let credited = row.cell_index;
                let was_terminal = row.state == SweepRunState::Terminal;
                row.state = SweepRunState::Terminal;
                if row.ended_at_ns.is_none() {
                    row.ended_at_ns = ended_at_ns.map(DecimalI64);
                }
                // A terminal is confirmed once. A second terminal for the same
                // child is either the same fact repeated or a contradiction,
                // and neither re-decides the child: adopting the later outcome
                // would leave the row reporting one outcome while the cell
                // counters — already moved for the first one — report another.
                // The first confirmed outcome stands, and the per-cell counters
                // move with it.
                if !was_terminal {
                    row.outcome = Some(*outcome);
                    // Only a successful terminal can still be waiting for a
                    // summary. A failed or cancelled trial will never publish
                    // one, so marking it pending would claim a summary is still
                    // coming when none ever will.
                    row.summary_pending =
                        *outcome == SweepRunOutcome::Succeeded && row.headline.is_empty();
                    // The row's own coordinate, not the one this frame named:
                    // `trial()` keeps an existing row where it already was, and
                    // the counters must agree with the cell the row is pooled
                    // into. The two can differ only through a producer fault,
                    // and a fault must not be able to split a trial's count
                    // from its statistics.
                    self.record_terminal(credited, *outcome);
                }
                // A terminal moves the row out of the provisional bucket (into
                // the authoritative one when it succeeded), so the cell it is
                // pooled into is rebuilt — its own coordinate, the one the
                // counters moved for.
                dirty = Some(credited);
            }
            SweepObservation::TrialHeadline { id, values } => {
                if let Some(row) = self.view.trials.get_mut(id) {
                    row.headline = values.clone();
                    row.headline.retain(|_, value| value.is_finite());
                    row.summary_pending = false;
                    // The headline is the only thing the aggregates read, so a
                    // headline for a row in hand is exactly what makes its cell
                    // stale. A headline for an unknown child changes nothing and
                    // rebuilds nothing.
                    dirty = Some(row.cell_index);
                }
            }
            SweepObservation::TrialProgress {
                id,
                progress_percent,
            } => {
                if let Some(row) = self.view.trials.get_mut(id) {
                    row.progress_percent = finite_observation(Some(*progress_percent));
                }
            }
            SweepObservation::TrialVitals {
                id,
                workers_ready,
                workers_total,
                model,
            } => {
                if let Some(row) = self.view.trials.get_mut(id) {
                    if workers_ready.is_some() {
                        row.workers_ready = *workers_ready;
                    }
                    if workers_total.is_some() {
                        row.workers_total = *workers_total;
                    }
                    if model.is_some() {
                        row.model = model.clone();
                    }
                }
            }
            SweepObservation::CellConverged { index } => {
                if let Some(row) = self.view.cells.get_mut(&index.to_string()) {
                    row.converged = true;
                }
            }
            SweepObservation::Cooldown { seconds } => {
                self.view.cooldown_seconds = finite_observation(Some(*seconds));
            }
            SweepObservation::CooldownEnded => self.view.cooldown_seconds = None,
            SweepObservation::Finished => self.view.finished = true,
        }
        if let Some(index) = dirty {
            self.recompute_cell(index);
        }
        self.view.revision = DecimalU64(self.view.revision.get().saturating_add(1));
    }

    fn trial(&mut self, id: &str, cell_index: u32, trial: u32) -> &mut SweepRunRow {
        // The row and the cell index are disjoint fields, so a brand-new row
        // can be registered in the cell index in the same step that builds it.
        let cell_trials = &mut self.cell_trials;
        match self.view.trials.entry(id.to_owned()) {
            Entry::Occupied(existing) => existing.into_mut(),
            Entry::Vacant(vacant) => {
                cell_trials
                    .entry(cell_index)
                    .or_default()
                    .insert(id.to_owned());
                vacant.insert(SweepRunRow {
                    id: id.to_owned(),
                    cell_index,
                    trial,
                    state: SweepRunState::Planned,
                    outcome: None,
                    started_at_ns: None,
                    ended_at_ns: None,
                    headline: BTreeMap::new(),
                    summary_pending: false,
                    progress_percent: None,
                    workers_ready: None,
                    workers_total: None,
                    model: None,
                })
            }
        }
    }

    fn record_terminal(&mut self, cell_index: u32, outcome: SweepRunOutcome) {
        if let Some(cell) = self.view.cells.get_mut(&cell_index.to_string()) {
            match outcome {
                SweepRunOutcome::Succeeded => {
                    cell.trials_completed = cell.trials_completed.saturating_add(1);
                }
                SweepRunOutcome::Failed => {
                    cell.trials_failed = cell.trials_failed.saturating_add(1);
                }
                SweepRunOutcome::Cancelled => {
                    cell.trials_cancelled = cell.trials_cancelled.saturating_add(1);
                }
            }
        }
    }

    /// Recomputes one cell's authoritative and provisional statistics.
    ///
    /// Authoritative values come only from confirmed-terminal successful
    /// trials that published a summary; provisional values come from trials
    /// still in flight. The two are never pooled, so a cell that is half done
    /// cannot be read as a measured result.
    ///
    /// The cell's trials are visited in the order `view.trials` would present
    /// them (ascending identity), so the samples — and therefore the mean,
    /// dispersion, and count derived from them — are exactly what a rebuild
    /// over the whole sweep would produce. A cell with no row yet is left
    /// alone: nothing reads statistics off a cell the plan has not named.
    fn recompute_cell(&mut self, index: u32) {
        let mut authoritative: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut provisional: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        if let Some(ids) = self.cell_trials.get(&index) {
            for id in ids {
                let Some(trial) = self.view.trials.get(id) else {
                    continue;
                };
                let bucket = match trial.state {
                    SweepRunState::Terminal
                        if trial.outcome == Some(SweepRunOutcome::Succeeded) =>
                    {
                        &mut authoritative
                    }
                    SweepRunState::Terminal => continue,
                    SweepRunState::Planned | SweepRunState::Unknown => continue,
                    SweepRunState::Admitted
                    | SweepRunState::Profiling
                    | SweepRunState::Processing
                    | SweepRunState::Executing
                    | SweepRunState::CancelRequested => &mut provisional,
                };
                for (tag, value) in &trial.headline {
                    if !value.is_finite() {
                        continue;
                    }
                    // A tag the bucket already carries is updated through its
                    // existing key; only the first contribution clones it.
                    match bucket.get_mut(tag.as_str()) {
                        Some(samples) => samples.push(*value),
                        None => {
                            bucket.insert(tag.clone(), vec![*value]);
                        }
                    }
                }
            }
        }
        if let Some(cell) = self.view.cells.get_mut(&index.to_string()) {
            cell.authoritative = summarize(authoritative);
            cell.provisional = summarize(provisional);
        }
    }
}

/// Mean, dispersion, and sample count for one bucket of observations.
///
/// The sample standard deviation is reported alongside the coefficient of
/// variation rather than left for a renderer to derive: `cv * |mean|` is the
/// same claim only when both are already present, and a renderer that
/// recomputed it would be deriving a measured value of its own.
///
/// Consumes the bucket so each tag's key moves into the result instead of
/// being cloned a second time.
fn summarize(values: BTreeMap<String, Vec<f64>>) -> BTreeMap<String, CellStat> {
    let mut out = BTreeMap::new();
    for (tag, samples) in values {
        if samples.is_empty() {
            continue;
        }
        let count = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / count;
        if !mean.is_finite() {
            continue;
        }
        let (std, cv) = if samples.len() > 1 {
            let variance = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (count - 1.0);
            let std = variance.sqrt();
            let cv = if mean == 0.0 {
                None
            } else {
                Some(std / mean.abs())
            };
            (Some(std), cv)
        } else {
            (None, None)
        };
        out.insert(
            tag,
            CellStat {
                value: mean,
                cv: finite_observation(cv),
                std: finite_observation(std),
                n: u32::try_from(samples.len()).ok(),
            },
        );
    }
    out
}
