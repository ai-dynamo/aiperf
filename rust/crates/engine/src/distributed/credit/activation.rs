// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deciding whether a run is driven by the controller's credit issuer, and with
//! what per-phase admission.
//!
//! [`super::issuer`] owns the loop; this module owns the *admission* in
//! front of it: whether controller-owned routing applies to a given run at all,
//! and — when it does — the [`IssuerPhase`] list derived from that run's
//! authored phases.
//!
//! # Why admission has to fail closed rather than fall back
//!
//! Both halves of controller-owned routing select themselves from the same
//! authored run. The worker-group half
//! ([`aiperf_workloads::scheduling::credit_work`]) binds its credit lane and waits for work
//! whenever it is a controller child under
//! [`DispatchMode::Centralized`];
//! it has no way to discover that the controller decided not to issue. So a
//! controller that quietly declined an unsupported run shape would leave every
//! worker group parked on a lane nobody sends on, and the run would hang until
//! the collect timeout with no diagnostic.
//!
//! Every unsupported shape is therefore an error at admission — before a single
//! worker group is launched — naming the exact field that is unsupported. A
//! caller that wants the autonomous path asks for a different dispatch mode.
//!
//! # What the shipped issuer actually models
//!
//! [`IssuerPhase`] expresses a `requests`/`sessions`/`duration` bound, an
//! in-flight concurrency cap, a prefill-concurrency gate, and a
//! constant/Poisson/Gamma arrival process at a fixed mean rate, and
//! [`CorpusConversationCursor`](super::issuer::CorpusConversationCursor)
//! walks a corpus of known size with real per-conversation turn counts. That
//! is the whole supported surface today, and the checks below are exactly its
//! boundary — not a conservative under-approximation of it.
//!
//! The time-varying actuators `concurrency_ramp`, `prefill_ramp`, `rate_ramp`,
//! and `rate_series` are admitted too, and projected onto [`IssuerPhase`]'s own
//! actuator fields: the issuer spawns the same `aiperf_workloads::timing` drivers the
//! local scheduled path spawns, over the same seed hierarchy
//! (`run_rng_root`).
//!
//! `adaptive_scale` is admitted as well, for the `concurrency`,
//! `prefill_concurrency`, and `request_rate` control variables, and lowered by
//! `issuer_adaptive` onto the same `AdaptiveRunConfig` the local path lowers
//! its own onto. The feedback it closes over is a bounded periodic window
//! report on the credit lane: the adaptive controller itself assesses on
//! a tumbling window of at least one second, so a periodic aggregate is the
//! whole of what it consumes. `users` is admitted on a `user_centric` phase,
//! whose population lives in a per-phase
//! [`UserCentricCursor`](super::user_centric_cursor::UserCentricCursor), and
//! refused by name on every other phase shape.
//!
//! A graph/DAG run is admitted as a *whole-trace* run — see
//! `is_graph_run`, which records what that means for the cursor,
//! the turn model, and the sampler. The WEKA `agentic_replay` engine is
//! not a whole-trace graph run: it requires centralized dispatch and is admitted
//! as [`ControllerRoutingPlan::ControllerOwnedAgentic`], whose credits are
//! single agentic nodes driven by the controller's own agentic driver (see
//! [`super::agentic_routing`]), never whole-trace graph credits.
//!
//! # Content versus metadata, for the multi-turn case
//!
//! The controller needs no dataset *content* to drive a multi-turn run. Each
//! worker group already resolves the full corpus locally, unpartitioned, and
//! materializes whatever conversation the controller names by absolute draw
//! position
//! (`aiperf_workloads::multiturn::NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver`).
//! The only thing the controller cannot derive from the credit itself is *how
//! many turns* the conversation at a draw position has — which decides
//! `is_final_turn` and whether a terminal releases a continuation. So
//! the controller takes one compact metadata projection, the per-draw-position
//! turn-count vector in
//! [`DistributedCorpusFacts`],
//! from the corpus load it already performs for capacity, and nothing about the
//! dataset is broadcast or shipped.
//!
//! That projection is authoritative only because the controller composes the
//! *same* corpus the worker groups compose: the controller composes it with
//! the run's effective seed — the authored one, or the shared one
//! `resolve_distributed_seed` derives for every worker group's envelope — so a
//! seeded composition (a synthetic turn distribution) matches what the worker
//! groups execute.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use anyhow::{Context, Result, anyhow, bail, ensure};

use aiperf_core::clock::Clock;
use aiperf_core::clock::real_clock::RealClock;
use aiperf_core::clock::real_clock::RealClockAnchor;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::adaptive::runtime::MIN_ASSESSMENT_PERIOD_NS;
use aiperf_workloads::adaptive::{
    AdaptiveControlVariable, AdaptiveRunConfig, AdaptiveStepConfig, CorrelationContext, SlaFilter,
    positive_seconds_to_ns,
};

use crate::kernel::distributed_hooks::DistributedCorpusFacts;
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::config::model::{BenchmarkRun, DispatchMode};

use aiperf_workloads::timing::RampCurve;
use aiperf_workloads::timing::rate_series::RateSeriesSchedule;

use super::super::corpus_draw::CorpusDrawPlan;
use super::super::user_centric_cursor::UserCentricShape;
use super::issuer::{
    ArrivalShape, CreditIssuerError, IssuerNoMoreWorkCertificate, IssuerOutcome, IssuerPhase,
    IssuerRamp,
};
use super::protocol::flow::CreditPeerPlan;

/// Upper bound on a `user_centric` phase's simulated population, authored or
/// adaptive-maximum.
///
/// The controller is a single process simulating every seeded user's virtual
/// history (`UserCentricCursor::new`'s `Vec::with_capacity(users)` and per-user
/// heap entries); unlike a worker group's per-request load, this allocation
/// lands on the one process a whole distributed run depends on. A generous
/// ceiling still rejects a clearly-misauthored config before launch rather
/// than after.
const MAX_USER_CENTRIC_POPULATION: u32 = 1_000_000;

/// The arrival-generator and ramp-actuator root, derived exactly as the local
/// scheduled path derives its own: the run root itself, beneath which the
/// interval generator derives the oracle's per-distribution stream
/// (`timing.request.{poisson,gamma}_interval`) and every Poisson ramp the
/// oracle's `timing.ramp.poisson` stream, every phase restarting them.
///
/// The root must be fixed here, at the run's single issuer, and never per
/// worker group: N independently seeded streams do not superpose into one
/// reproducible aggregate arrival process.
fn run_rng_root(effective_seed: Option<u64>) -> RngRoot {
    RngRoot::new(effective_seed)
}

/// Project one authored ramp onto the issuer's [`IssuerRamp`], rejecting a
/// strategy name or duration the issuer cannot drive.
fn issuer_ramp(
    ramp: &aiperf_core::config::model::phase::Ramp,
    rng_root: RngRoot,
    phase_name: &str,
    field: &str,
) -> Result<IssuerRamp> {
    let curve = match ramp.strategy.to_ascii_lowercase().as_str() {
        "linear" => RampCurve::Linear,
        "exponential" => RampCurve::Exponential,
        "poisson" => RampCurve::Poisson,
        other => bail!(
            "phase {phase_name:?}'s {field}.strategy {other:?} is not a ramp curve; expected \
             linear, exponential, or poisson"
        ),
    };
    ensure!(
        ramp.duration.is_finite() && ramp.duration > 0.0,
        "phase {phase_name:?}'s {field}.duration must be finite and greater than zero, got {}",
        ramp.duration
    );
    Ok(IssuerRamp {
        duration_seconds: ramp.duration,
        curve,
        rng_root,
    })
}

/// Project one authored `adaptive_scale` onto the lowered controller
/// configuration the issuer drives, refusing anything the controller-owned
/// admission cannot satisfy.
///
/// # Why the preconditions are checked here
///
/// The local scheduled path enforces the equivalent set at
/// driver-construction time (`crate::runtime`'s `adaptive_runtime_extension`),
/// where a failure aborts one process. Here a failure mid-phase would arrive
/// after every worker group has already been launched and is already generating
/// load, so each one is checked before that happens — the same discipline the
/// ramp actuators' preconditions already follow in this function.
///
/// # `users` is admitted on exactly one phase shape
///
/// The `users` actuator resizes a population of independent session loops,
/// which only a `user_centric` phase has. Controller-owned routing models that
/// phase now (its population lives in a per-phase
/// [`UserCentricCursor`](super::user_centric_cursor::UserCentricCursor)), so
/// `users` is admitted there and refused by name everywhere else — the operator
/// is told which field is wrong rather than handed a controller that would
/// silently turn nothing.
///
/// The converse also holds: a `user_centric` phase admits `users` and nothing
/// else. Its concurrency cap is a *session* pool held from a user's first turn
/// to its last, not the per-turn in-flight cap this issuer bounds, so an
/// adaptive controller aimed at `concurrency` here would move a different
/// quantity than the one the operator authored.
#[allow(clippy::too_many_arguments)]
fn issuer_adaptive(
    spec: &aiperf_core::config::model::phase::AdaptiveScale,
    run: &BenchmarkRun,
    common: &aiperf_core::config::model::phase::PhaseCommon,
    index: usize,
    profiling_index: Option<usize>,
    concurrency: Option<u32>,
    prefill_concurrency: Option<usize>,
    rate_per_sec: Option<f64>,
    is_user_centric: bool,
) -> Result<AdaptiveRunConfig> {
    let name = common.name.as_str();
    let control_variable = spec
        .control_variable
        .parse::<AdaptiveControlVariable>()
        .with_context(|| format!("phase {name:?}'s adaptive_scale.control_variable"))?;
    ensure!(
        !common.exclude_from_results,
        "phase {name:?} authors adaptive_scale on a warmup phase; adaptive_scale is supported only \
         on profiling phases"
    );
    ensure!(
        common
            .duration
            .is_some_and(|duration| duration.is_finite() && duration > 0.0),
        "phase {name:?} authors adaptive_scale but no positive duration; the adaptive controller \
         needs a phase long enough to assess more than once"
    );
    let minimum = number_field(&spec.minimum, name, "minimum")?;
    let maximum = number_field(&spec.maximum, name, "maximum")?;
    ensure!(
        maximum > minimum,
        "phase {name:?}'s adaptive_scale.maximum ({maximum}) must be greater than its minimum \
         ({minimum})"
    );
    ensure!(
        !is_user_centric || control_variable == AdaptiveControlVariable::Users,
        "phase {name:?} is a user_centric phase, whose only controller-owned adaptive control \
         variable is `users`: its concurrency cap is a per-session pool rather than the per-turn \
         in-flight cap this issuer bounds, and its cadence is set by `users`/`rate` rather than by \
         an arrival rate an actuator could retarget"
    );
    match control_variable {
        AdaptiveControlVariable::Concurrency => {
            ensure!(
                concurrency.is_some_and(|cap| cap > 0),
                "phase {name:?} authors an adaptive concurrency controller but no concurrency cap \
                 for it to control"
            );
            ensure!(
                common.concurrency_ramp.is_none(),
                "phase {name:?} authors both adaptive concurrency and a concurrency_ramp; two \
                 actuators would fight over the same admission cap"
            );
            ensure!(
                minimum >= 1.0,
                "phase {name:?}'s adaptive concurrency minimum must be at least 1, got {minimum}"
            );
        }
        AdaptiveControlVariable::PrefillConcurrency => {
            ensure!(
                prefill_concurrency.is_some(),
                "phase {name:?} authors an adaptive prefill_concurrency controller but no positive \
                 prefill_concurrency cap for it to control"
            );
            ensure!(
                common.prefill_ramp.is_none(),
                "phase {name:?} authors both adaptive prefill_concurrency and a prefill_ramp; two \
                 actuators would fight over the same admission cap"
            );
            ensure!(
                minimum >= 1.0,
                "phase {name:?}'s adaptive prefill_concurrency minimum must be at least 1, got \
                 {minimum}"
            );
            let session_cap = concurrency.ok_or_else(|| {
                anyhow!(
                    "phase {name:?} authors an adaptive prefill_concurrency controller but no \
                     session concurrency cap to bound it by"
                )
            })?;
            ensure!(
                maximum <= f64::from(session_cap),
                "phase {name:?}'s adaptive prefill_concurrency maximum ({maximum}) must be at most \
                 its concurrency cap ({session_cap})"
            );
        }
        AdaptiveControlVariable::RequestRate => {
            ensure!(
                rate_per_sec.is_some(),
                "phase {name:?} authors an adaptive request_rate controller but has no authored \
                 request rate; its arrival timing is bounded by a concurrency cap, not by a rate \
                 an actuator could retarget"
            );
            ensure!(
                common.rate_ramp.is_none() && common.rate_series.is_none(),
                "phase {name:?} authors adaptive request_rate together with a rate_ramp or \
                 rate_series; two actuators would fight over the same arrival rate"
            );
            ensure!(
                minimum > 0.0,
                "phase {name:?}'s adaptive request_rate minimum must be positive, got {minimum}"
            );
        }
        AdaptiveControlVariable::Users => {
            ensure!(
                is_user_centric,
                "phase {name:?} authors an adaptive `users` controller but is not a user_centric \
                 phase; there is no simulated user population for it to resize"
            );
            // The population is seeded at this minimum rather than at the
            // authored `users`, matching what the local path does when an
            // adaptive users controller owns the phase
            // (`crate::phase::execute::dataset_build`'s
            // `build_controller_credit_phase_plan` peer, `dataset_build`'s
            // `initial_users`). A population that started at
            // the authored value would spend the run's first assessment windows
            // walking back down to the controller's own floor.
            ensure!(
                minimum >= 1.0,
                "phase {name:?}'s adaptive users minimum must be at least 1, got {minimum}"
            );
            ensure!(
                maximum <= f64::from(MAX_USER_CENTRIC_POPULATION),
                "phase {name:?}'s adaptive users maximum ({maximum}) exceeds the \
                 {MAX_USER_CENTRIC_POPULATION}-user sanity ceiling the controller's \
                 single-process population simulation supports"
            );
        }
    }
    let assessment_period_ns =
        positive_seconds_to_ns(spec.assessment_period_seconds, "adaptive assessment period")?;
    ensure!(
        assessment_period_ns >= MIN_ASSESSMENT_PERIOD_NS,
        "phase {name:?}'s adaptive_scale.assessment_period_seconds is below the {} s floor the \
         adaptive controller supports",
        MIN_ASSESSMENT_PERIOD_NS as f64 / 1e9
    );
    let step = match spec.step_policy.as_str() {
        "sla_margin" => AdaptiveStepConfig::SlaMargin {
            base_step: usize::try_from(spec.base_step)
                .with_context(|| format!("phase {name:?}'s adaptive_scale.base_step"))?,
            max_step_multiplier: usize::try_from(spec.max_step_multiplier)
                .with_context(|| format!("phase {name:?}'s adaptive_scale.max_step_multiplier"))?,
        },
        "fixed_percent_step" => {
            ensure!(
                spec.step_percent.is_finite() && spec.step_percent > 0.0,
                "phase {name:?}'s adaptive_scale.step_percent must be positive and finite, got \
                 {}",
                spec.step_percent
            );
            AdaptiveStepConfig::FixedPercent {
                percent: spec.step_percent,
            }
        }
        other => bail!(
            "phase {name:?}'s adaptive_scale.step_policy {other:?} is not a step policy; expected \
             sla_margin or fixed_percent_step"
        ),
    };
    let sla_filters = spec
        .sla_filters
        .iter()
        .map(|filter| {
            SlaFilter::new(
                filter.metric_tag.clone(),
                filter.stat.parse()?,
                filter.op.parse()?,
                filter.threshold,
            )
            .map_err(anyhow::Error::from)
        })
        .collect::<Result<Vec<_>>>()
        .with_context(|| format!("phase {name:?}'s adaptive_scale.sla_filters"))?;
    Ok(AdaptiveRunConfig {
        control_variable,
        minimum,
        maximum,
        assessment_period_ns,
        sustain_duration_ns: positive_seconds_to_ns(
            spec.sustain_duration_seconds,
            "adaptive sustain duration",
        )?,
        min_completed_requests: usize::try_from(spec.min_completed_requests)
            .with_context(|| format!("phase {name:?}'s adaptive_scale.min_completed_requests"))?,
        sla_filters,
        step,
        // The controller writes its adaptive artifacts under its OWN artifact
        // directory, which is the run's: the adaptive controller is the
        // controller's, and a worker group has no adaptive phase of its own to
        // export.
        artifact_dir: aiperf_core::model::metrics::phase_export_dir(&run.artifact_dir, name)?,
        correlation: CorrelationContext {
            run_id: Some(run.benchmark_id.clone()),
            phase_id: name.to_owned(),
            phase_name: Some(name.to_owned()),
            phase_index: Some(index),
            profiling_index,
            phase_kind: Some(
                if common.exclude_from_results {
                    "warmup"
                } else {
                    "profiling"
                }
                .to_owned(),
            ),
            ..CorrelationContext::default()
        },
    })
}

/// Read one authored bound as a finite `f64`, preserving the authored wire form
/// until exactly this point.
fn number_field(value: &serde_json::Number, phase: &str, field: &str) -> Result<f64> {
    let parsed = value.as_f64().filter(|value| value.is_finite());
    parsed.ok_or_else(|| {
        anyhow!("phase {phase:?}'s adaptive_scale.{field} is not a finite number: {value}")
    })
}

/// How a distributed run's schedule is driven.
#[derive(Clone, Debug, PartialEq)]
pub enum ControllerRoutingPlan {
    /// Every worker group runs its own autonomous phase loop over its residue
    /// slice of the authored budget. Every dispatch mode but `Centralized`, and
    /// every non-distributed run.
    Autonomous,
    /// The controller issues every credit through one sticky router; worker
    /// groups execute only what they are handed.
    ControllerOwned {
        /// Per-phase admission, in authored phase order. The index is what
        /// travels as `PhaseComplete { phase }`.
        phases: Vec<IssuerPhase>,
        /// Worker groups this run is partitioned across — the real topology,
        /// used to derive each member's per-group accuracy width cap. A member's
        /// own typed run is normalized to one group, so it cannot supply this.
        worker_group_count: u32,
        /// Conversations the controller's cursor may address, which is the
        /// whole sampleable corpus (worker groups address absolute positions
        /// over it, with no residue filter).
        conversations: u64,
        /// Authored turn count per sampleable-corpus index, for a multi-turn
        /// run. `None` for a run certified single-turn, which keeps the
        /// uniform cursor and allocates nothing over a large corpus.
        turns_by_conversation: Option<Vec<u32>>,
        /// How each new session draws its conversation: the run's one sampler,
        /// owned here rather than by any worker group.
        draw: CorpusDrawPlan,
        /// Source-owned ordinary marker inputs, never worker-local mint state.
        cache_bust: Option<crate::kernel::distributed_hooks::DistributedCacheBustFacts>,
    },
    /// Legacy WEKA `agentic_replay` under centralized dispatch: the controller
    /// runs the agentic driver and routes every turn it issues as one
    /// node-level credit. Never the whole-trace graph credit path.
    ControllerOwnedAgentic {
        /// One unbounded issuer phase per lowered phase (the synthesized
        /// warmup barrier plus the authored phases). The driver owns every
        /// admission bound; the index is what travels as `PhaseComplete`.
        phases: Vec<IssuerPhase>,
        /// Worker groups this run is partitioned across.
        worker_group_count: u32,
        /// The controller's own agentic lowering, taken once at issuer spawn.
        execution: crate::kernel::distributed_hooks::DistributedAgenticExecution,
    },
}

impl ControllerRoutingPlan {
    /// Whether the controller issues every credit (any controller-owned arm).
    pub fn is_controller_owned(&self) -> bool {
        !matches!(self, Self::Autonomous)
    }

    /// Derive one worker group member's exact peer plan from the member's OWN
    /// typed partitioned run — the [`crate::distributed::controller::build_worker_group_run`]
    /// output it will actually execute — bound to this plan's normalized issuer
    /// phases. `None` for an autonomous run, which binds no controller issuer.
    ///
    /// The member's typed run is the only sound source: the controller's own
    /// run is UNPARTITIONED, so a plan derived from it would resolve the run's
    /// global worker width and apply the runtime clamp/floor to the wrong
    /// inputs — eight workers across three groups resolve to 3, 3, 2 per member,
    /// not eight. A binding value later resource negotiation authenticates, not
    /// an enforcement capability by itself.
    pub fn member_peer_plan(&self, member_run: &BenchmarkRun) -> Result<Option<CreditPeerPlan>> {
        match self {
            ControllerRoutingPlan::Autonomous => Ok(None),
            ControllerRoutingPlan::ControllerOwned {
                phases,
                conversations,
                worker_group_count,
                ..
            } => {
                // A static-accuracy run caps a member's width at its per-group
                // problem share; the corpus's sampleable capacity is the
                // problem count, and the plan carries the real topology group
                // count (a member's own typed run is normalized to one group).
                // Other runs bind no accuracy reduction.
                let accuracy_problem_count =
                    member_run.cfg.accuracy.as_ref().map(|_| *conversations);
                Ok(Some(
                    CreditPeerPlan::for_partition(
                        member_run,
                        accuracy_problem_count,
                        u64::from(*worker_group_count),
                    )?
                    // A graph loop's WARMUP phase is synthesized by the
                    // lowering, so the issuer's phase count is the lowered
                    // one, not the member's authored count.
                    .with_lowered_phase_count(phases.len())?
                    .with_issuer_bounds(phases)?,
                ))
            }
            ControllerRoutingPlan::ControllerOwnedAgentic {
                phases,
                worker_group_count,
                ..
            } => Ok(Some(
                CreditPeerPlan::for_partition(member_run, None, u64::from(*worker_group_count))?
                    .with_lowered_phase_count(phases.len())?
                    .with_issuer_bounds(phases)?,
            )),
        }
    }
}

/// Inputs the plan needs that are not derivable from the envelope alone.
#[derive(Clone, Copy, Debug)]
pub struct RoutingAdmissionFacts<'a> {
    /// Worker groups this run is partitioned across.
    pub worker_group_count: u32,
    /// Structural facts about the scheduled corpus, as the controller composed
    /// it. `None` for a run whose corpus the controller did not resolve.
    pub corpus: Option<&'a DistributedCorpusFacts>,
    /// Whether this run's dataset or phase budgets make it multi-turn, as the
    /// controller already determines for its merge backstop.
    pub is_multi_turn: bool,
}

/// Whether `run` is a graph/DAG run, and how one is driven under
/// controller-owned routing.
///
/// # Whole-trace placement
///
/// One controller-issued credit is one whole authored trace: its entire lowered
/// DAG runs on one worker group, atomically. That is what graph execution
/// already does everywhere else — locally through
/// [`CyclingGraphTraceSource`] and in the autonomous distributed path through
/// [`PartitionedGraphTraceSource`] — so nothing here has to place, refcount, or
/// re-join individual DAG nodes.
///
/// A whole-trace credit is therefore structurally a *single-turn* credit
/// (`turn_index: 0`, `is_final_turn: true`, no forks, no parked continuation),
/// and the cursor that emits it is
/// [`CorpusConversationCursor::uniform`](super::issuer::CorpusConversationCursor::uniform)
/// over the lowered template count, with no new cursor type and no new wire
/// field. [`IssuerPhase`] already expresses the `sessions`/`duration` bound a
/// graph phase is required to carry: `controller::validate_graph_distributed_phases`
/// refuses a `requests` budget outright, so `requests` is always `None` here.
///
/// # The worker group draws its own template, from `dispatch_ordinal`
///
/// The credit's `conversation_index` is deliberately NOT what a graph worker
/// group indexes with. The cursor emits `conversation_index = draw % conversations`,
/// which coincides with the `Sequential` template pick and **only** that one;
/// under `shuffle`/`random` the corpus index is an epoch lookup or a persistent
/// MT19937 draw, and a worker group that trusted `conversation_index` would
/// silently execute the sequential order while the run claimed to be shuffled.
///
/// So the worker group computes
/// `PermutationDraw::index(phase_credit_index, templates.len())` for every mode
/// (`aiperf_workloads::graph::credit_work`). The issuer assigns this logical
/// ordinal across groups within each phase, before placement. The draw is a pure
/// function of `(mode, base_seed, x, total)` — shuffle epochs and random streams
/// are memoized, not consumed. The same phase-local ordinal feeds fresh
/// `"phase-{phase}::{template}::instance-{ordinal}"` identities and report numbers.
/// The issuer's run-global `dispatch_ordinal` remains the transport/ledger
/// coordinate; prior warmup dispatches must not advance profiling identities.
///
/// That is why a graph run keeps the corpus-order cursor whatever its sampler,
/// unlike a scheduled run, where the *controller* replays the run's seeded
/// sampler ([`CorpusDrawPlan`]) and names the drawn index; here the worker
/// group performs the draw itself from an ordinal the controller merely names.
///
/// # What a graph run does NOT get
///
/// Graph adaptive concurrency uses per-worker `AdaptiveWindow` reports and the
/// controller's whole-trace session admission actuator. Node-prefill and rate
/// actuation remain separate graph seams. Per-conversation turn counts are
/// never derived — a graph
/// root is one trace, not a conversation with turns — so the multi-turn cursor
/// and its reproduction contract do not apply.
///
/// [`CyclingGraphTraceSource`]: aiperf_workloads::graph::workload::CyclingGraphTraceSource
/// [`PartitionedGraphTraceSource`]: aiperf_workloads::graph::workload::PartitionedGraphTraceSource
fn is_graph_run(run: &BenchmarkRun) -> bool {
    crate::distributed::kind::DistributedRunKind::detect_run(run)
        == crate::distributed::kind::DistributedRunKind::Graph
}

/// The refusal for a legacy WEKA `agentic_replay` run under a non-centralized
/// distributed dispatch mode. Same wording as the lowering's own guard
/// (`lower_legacy_agentic`), raised here at admission so no worker group is
/// launched only to refuse it mid-run.
pub(crate) const LEGACY_AGENTIC_REPLAY_REQUIRES_CENTRALIZED: &str =
    "agentic_replay requires centralized dispatch (runtime.dispatch = centralized)";

/// Why controller-owned routing has no usable corpus size for `run`, naming
/// the fault that actually applies rather than one shared message.
fn unresolved_corpus_refusal(is_graph: bool, capacity: Option<usize>) -> anyhow::Error {
    match (is_graph, capacity) {
        (true, None) => anyhow!(
            "controller-owned routing (`dispatch: centralized`) of a graph run needs the graph \
             corpus facts (the lowered whole-trace root count), which this run did not resolve; \
             the controller issues one whole trace per credit and cannot draw from a trace \
             corpus of unknown size"
        ),
        (true, Some(_)) => anyhow!(
            "controller-owned routing (`dispatch: centralized`) of a graph run resolved an empty \
             graph corpus (no lowered whole-trace roots); there is no trace to issue"
        ),
        (false, None) => anyhow!(
            "controller-owned routing (`dispatch: centralized`) needs the scheduled corpus \
             capacity, which this run did not resolve; the controller names absolute \
             conversation positions and cannot walk a corpus of unknown size"
        ),
        (false, Some(_)) => anyhow!(
            "controller-owned routing (`dispatch: centralized`) resolved an empty scheduled \
             corpus (no sampleable conversations); there is no conversation to issue"
        ),
    }
}

/// Admit a centralized legacy WEKA `agentic_replay` run onto node-level
/// agentic routing, from the controller's own agentic lowering.
///
/// Fails closed when that lowering is absent — including when only a graph
/// corpus was resolved — so an agentic run can never fall through to the
/// whole-trace graph credit path.
fn plan_agentic_routing(
    run: &BenchmarkRun,
    facts: RoutingAdmissionFacts<'_>,
) -> Result<ControllerRoutingPlan> {
    // The worker group verifies every node by a digest of the request body the
    // controller built with the HTTP endpoint materializer. Only the plain HTTP
    // transport and the chat endpoint are proven to build those exact bytes on
    // both sides (`test_agentic_distributed.rs`); any other combination would
    // be refused node by node mid-run, so refuse it before a worker launches.
    let transport_proven = matches!(
        run.cfg.transport,
        None | Some(aiperf_core::config::model::transport::Transport::Http)
    );
    let endpoint = run
        .cfg
        .endpoint
        .as_ref()
        .map(|endpoint| endpoint.endpoint_type.0.as_str());
    ensure!(
        transport_proven && matches!(endpoint, None | Some("chat")),
        "controller-owned agentic_replay across worker groups supports the HTTP transport \
         with the `chat` endpoint only (got transport {:?}, endpoint {:?}): every worker \
         group must rebuild byte-identical request bodies, which is proven only there; run \
         this transport or endpoint as a single-process benchmark",
        run.cfg.transport,
        endpoint
    );
    let agentic = facts
        .corpus
        .and_then(|corpus| corpus.agentic.as_ref())
        .ok_or_else(|| {
            anyhow!(
                "controller-owned routing (`dispatch: centralized`) of agentic_replay needs the \
                 controller's own agentic lowering (lane plan and compiled dataset), which this \
                 run did not resolve; the controller drives every agentic turn and cannot \
                 schedule a corpus it has not lowered"
            )
        })?;
    ensure!(
        agentic.phase_count > 0,
        "controller-owned agentic_replay lowered no phases; there is nothing to drive"
    );
    ensure!(
        agentic.root_conversations > 0,
        "controller-owned agentic_replay lowered an empty trajectory corpus (no roots); there \
         is no agentic tree to replay"
    );
    let identities = facts
        .corpus
        .map(|corpus| &corpus.phase_identities)
        .filter(|identities| identities.len() == agentic.phase_count)
        .ok_or_else(|| {
            anyhow!(
                "controller-owned agentic_replay lowered {} phase(s) but {} phase identities; \
                 the controller and worker groups cannot agree on warmup gates",
                agentic.phase_count,
                facts
                    .corpus
                    .map_or(0, |corpus| corpus.phase_identities.len())
            )
        })?;
    let phases = identities
        .iter()
        .map(|identity| IssuerPhase {
            name: identity.name.clone(),
            is_warmup: identity.kind == aiperf_core::model::metrics::Phase::Warmup,
            profiling: identity.kind == aiperf_core::model::metrics::Phase::Profiling,
            ..IssuerPhase::default()
        })
        .collect();
    Ok(ControllerRoutingPlan::ControllerOwnedAgentic {
        phases,
        worker_group_count: facts.worker_group_count,
        execution: agentic.execution.clone(),
    })
}

/// Refuse an authored rate series that controller-owned routing cannot run: a
/// series on a phase that is not rate-controlled, or one whose points break
/// the shared point rule. Same rules and wording as the engine's plan
/// validation.
///
/// Pure — it reads only the authored phases, never corpus facts — so a
/// controller applies it before preparing its results root, and
/// [`plan_controller_owned_routing`] applies it before the legacy agentic
/// branch, which plans from its lowering and never reads a phase's series.
/// Autonomous (non-centralized) runs leave the series to each worker group's
/// plan validation, which refuses it only after launch.
pub fn admit_controller_rate_series(run: &BenchmarkRun) -> Result<()> {
    use aiperf_core::config::model::phase::PhaseKind;

    if aiperf_core::config::model::resolve_dispatch(&run.cfg) != DispatchMode::Centralized {
        return Ok(());
    }
    for (index, phase) in run.cfg.phases.iter().flatten().enumerate() {
        let Some(series) = &phase.common.rate_series else {
            continue;
        };
        let refusal = match &phase.kind {
            PhaseKind::Poisson { .. }
            | PhaseKind::NeymanScott { .. }
            | PhaseKind::BartlettLewis { .. }
            | PhaseKind::Cox { .. }
            | PhaseKind::Gamma { .. }
            | PhaseKind::Constant { .. } => series.validate(),
            PhaseKind::UserCentric { .. } => {
                Err(anyhow!("user-centric phases do not support rate_series"))
            }
            _ => Err(anyhow!(
                "phase {index} rate_series requires a rate-controlled phase type"
            )),
        };
        refusal.with_context(|| {
            format!(
                "controller-owned routing rejected phase {:?}'s rate_series",
                phase.common.name
            )
        })?;
    }
    Ok(())
}

/// Refuse the recorded formats whose whole-trace timing cannot be represented
/// by controller-issued linear schedules. Format resolution runs before this
/// admission, including sources deferred until source landing, so this gate is
/// self-contained rather than depending on the later missing-schedule error.
fn admit_centralized_weka_or_tracelab_fixed_schedule(run: &BenchmarkRun) -> Result<()> {
    if aiperf_core::config::model::resolve_dispatch(&run.cfg) != DispatchMode::Centralized
        || !run.cfg.phases.iter().flatten().any(|phase| {
            matches!(
                phase.kind,
                aiperf_core::config::model::phase::PhaseKind::FixedSchedule { .. }
            )
        })
    {
        return Ok(());
    }
    let is_weka_or_tracelab = run.cfg.datasets.iter().flatten().any(|dataset| {
        matches!(
            aiperf_core::config::model::workload_kind::dataset_format_token(dataset),
            Some("weka_trace" | "tracelab")
        )
    });
    ensure!(
        !is_weka_or_tracelab,
        "recorded WEKA/TraceLab graph fixed_schedule requires runtime.dispatch = independent \
         behind a controller: the controller has no graph replay schedule to issue"
    );
    Ok(())
}

/// Decide how `run`'s schedule is driven, failing closed on a `Centralized`
/// distributed run whose shape the controller's issuer cannot express, and on
/// a legacy WEKA `agentic_replay` run under any other dispatch (see
/// [`LEGACY_AGENTIC_REPLAY_REQUIRES_CENTRALIZED`]). A centralized legacy
/// agentic run is admitted as node-level agentic routing, never as graph
/// credits.
pub fn plan_controller_owned_routing(
    run: &BenchmarkRun,
    facts: RoutingAdmissionFacts,
) -> Result<ControllerRoutingPlan> {
    // The config-owned resolver: an unset selector is `centralized` here too.
    let dispatch = aiperf_core::config::model::resolve_dispatch(&run.cfg);

    // Ahead of every branch below, including the legacy agentic one, which
    // plans from its lowering and would otherwise never check a series.
    admit_controller_rate_series(run)?;

    // Before the dispatch split: the autonomous arm would otherwise launch
    // worker groups that each refuse the legacy lowering mid-run, and the
    // centralized arm would misroute it through the whole-trace graph path.
    if aiperf_core::config::model::workload_kind::selects_trajectory_replay_engine(&run.cfg)
        .map_err(anyhow::Error::msg)?
    {
        if dispatch != DispatchMode::Centralized {
            bail!(LEGACY_AGENTIC_REPLAY_REQUIRES_CENTRALIZED);
        }
        return plan_agentic_routing(run, facts);
    }

    // The graph engine's AgentPerf v2 loop: the controller drives its lanes
    // and worker groups execute the lane instances it names. An autonomous
    // worker group would replay lanes it cannot see.
    let graph_loop = facts
        .corpus
        .and_then(|corpus| corpus.graph.as_ref())
        .and_then(|graph| graph.graph_loop.clone());
    if dispatch != DispatchMode::Centralized {
        ensure!(
            graph_loop.is_none(),
            "the agentperf-v2 loop on --replay-engine graph runs across worker groups only under \
             controller-owned routing (runtime.dispatch = centralized): the controller drives \
             every loop lane"
        );
        return Ok(ControllerRoutingPlan::Autonomous);
    }

    // Whole-trace graph routing, admitted rather than refused. See
    // `is_graph_run` for the ruling this key selects. A native graph run
    // resolves its corpus facts from the controller's own lowering
    // (`sampleable_capacity` is the lowered root-template count), so it takes
    // the same capacity gate below; only the refusal text differs.
    let is_graph = is_graph_run(run);
    if is_graph {
        admit_centralized_weka_or_tracelab_fixed_schedule(run)?;
    }

    // A worker group executes controller-issued credits at any local width:
    // a scheduled group runs `run_centralized` (a lone worker hosts its credits
    // on the issuer's reactor), a graph group places whole traces on its own
    // placement.

    let capacity = facts.corpus.map(|corpus| corpus.sampleable_capacity);
    let conversations = match capacity {
        Some(capacity) if capacity > 0 => capacity as u64,
        _ => return Err(unresolved_corpus_refusal(is_graph, capacity)),
    };

    let authored = run
        .cfg
        .phases
        .as_ref()
        .filter(|phases| !phases.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("controller-owned routing requires an authored, non-empty phase list")
        })?;

    // The run's effective seed: the authored one, or the shared one the
    // controller derives for every worker group's envelope when the author gave
    // none. Reading it here rather than only `run.random_seed` is what makes a
    // seedless run's arrival process reproducible too, since both sides of the
    // run already agree on this value.
    let effective_seed = run
        .random_seed
        .or_else(|| crate::distributed::controller::resolve_distributed_seed(run));
    let mut phases = Vec::with_capacity(authored.len());
    for (index, phase) in authored.iter().enumerate() {
        let common = &phase.common;
        let name = common.name.as_str();
        // The ordinary worker credit driver still owns its command receive loop
        // until returns drain. Phase DTOs cannot make that loop safely overlap
        // a successor; refuse instead of silently serializing or stealing work.
        if !is_graph
            && common.seamless
            && let Some(previous) = index.checked_sub(1).and_then(|index| authored.get(index))
            && aiperf_core::config::model::phase::semantic_phase_role(
                &previous.common.name,
                previous.common.kind,
                previous.common.exclude_from_results,
            ) != aiperf_core::config::model::phase::PhaseRole::Warmup
        {
            bail!(
                "phase {name:?} requests seamless distributed centralized execution, but ordinary worker credit issuance-complete/return-drained overlap is unavailable; remove seamless to use the synchronous drain contract"
            );
        }
        // A loop's primers are real controller-routed graph work, not a local
        // warmup directive: the controller must place them before it opens
        // profiling, exactly as the single-process runtime does.
        let graph_directive = is_graph
            && graph_loop.is_none()
            && aiperf_workloads::graph::phase::is_graph_warmup_directive(common);
        let (pattern, rate, smoothness, mut concurrency, authored_population) = match &phase.kind {
            aiperf_core::config::model::phase::PhaseKind::Concurrency { concurrency } => (
                ArrivalPattern::ConcurrencyBurst,
                None,
                None,
                Some(*concurrency),
                None,
            ),
            aiperf_core::config::model::phase::PhaseKind::Poisson { rate, concurrency } => (
                ArrivalPattern::Poisson,
                Some(*rate),
                None,
                *concurrency,
                None,
            ),
            aiperf_core::config::model::phase::PhaseKind::NeymanScott {
                rate,
                concurrency,
                cluster_size,
                cluster_span,
            } => (
                ArrivalPattern::NeymanScott {
                    cluster_size: *cluster_size,
                    cluster_span: *cluster_span,
                },
                Some(*rate),
                None,
                *concurrency,
                None,
            ),
            aiperf_core::config::model::phase::PhaseKind::BartlettLewis {
                rate,
                concurrency,
                cluster_size,
                cluster_span,
            } => (
                ArrivalPattern::BartlettLewis {
                    cluster_size: *cluster_size,
                    cluster_span: *cluster_span,
                },
                Some(*rate),
                None,
                *concurrency,
                None,
            ),
            aiperf_core::config::model::phase::PhaseKind::Cox {
                rate,
                concurrency,
                intensity_shape,
                intensity_interval,
            } => (
                ArrivalPattern::Cox {
                    intensity_shape: *intensity_shape,
                    intensity_interval: *intensity_interval,
                },
                Some(*rate),
                None,
                *concurrency,
                None,
            ),
            aiperf_core::config::model::phase::PhaseKind::Constant { rate, concurrency } => (
                ArrivalPattern::Constant,
                Some(*rate),
                None,
                *concurrency,
                None,
            ),
            aiperf_core::config::model::phase::PhaseKind::Gamma {
                rate,
                concurrency,
                smoothness,
            } => (
                ArrivalPattern::Gamma,
                Some(*rate),
                *smoothness,
                *concurrency,
                None,
            ),
            // A user_centric phase has no arrival *process* at all: its timing
            // is a closed-loop population, so the rate is deliberately left
            // `None` here (selecting the issuer's unpaced arm) and travels in
            // the population shape instead. The `pattern` is inert for the same
            // reason -- no interval generator is ever built for this phase.
            aiperf_core::config::model::phase::PhaseKind::UserCentric {
                rate,
                users,
                concurrency,
            } => (
                ArrivalPattern::Constant,
                None,
                None,
                *concurrency,
                Some((*users, *rate)),
            ),
            // Replay timing belongs to the cursor; its session pool and the
            // issuer's first-token pool still enforce the authored ceilings.
            aiperf_core::config::model::phase::PhaseKind::FixedSchedule { concurrency, .. } => {
                (ArrivalPattern::Constant, None, None, *concurrency, None)
            }
            // `source_paced` is graph-only, and the graph source owns its
            // arrival pace (stream slots or per-tree arrival offsets): every
            // worker group drives its own share locally. An unset dispatch
            // resolves `independent` for such a run and config validation
            // refuses an authored `centralized`, and the graph runtime refuses
            // a `source_paced` phase on the controller lane. This arm therefore authors no rate, no concurrency cap and no
            // population, and does not claim to pace. The phase's `requests` /
            // `sessions` / `duration` bound (enforced just below) still caps
            // admission.
            aiperf_core::config::model::phase::PhaseKind::SourcePaced { .. } => {
                (ArrivalPattern::ConcurrencyBurst, None, None, None, None)
            }
        };
        let fixed_schedule = match &phase.kind {
            aiperf_core::config::model::phase::PhaseKind::FixedSchedule { .. } => {
                let schedule = facts
                    .corpus
                    .and_then(|corpus| {
                        corpus
                            .fixed_schedules
                            .iter()
                            .find(|schedule| schedule.phase_index == index)
                    })
                    .ok_or_else(|| {
                        let autonomous_remedy = if is_graph {
                            "; for a recorded graph fixed schedule, use \
                             `runtime.dispatch = independent` so the graph runtime owns \
                             whole-trace timing"
                        } else {
                            ""
                        };
                        anyhow!(
                            "controller-owned routing needs fixed_schedule phase {name:?}'s \
                             replay schedule, which this run's corpus did not resolve{autonomous_remedy}"
                        )
                    })?;
                ensure!(
                    common.adaptive_scale.is_none(),
                    "fixed_schedule phase {name:?} owns no adaptive_scale control"
                );
                Some(std::sync::Arc::new(schedule.clone()))
            }
            _ => None,
        };
        // Keep the authored wire cap while bounding an uncapped replay by its
        // filtered trace, as the local and hosted runtimes do.
        let requests = match &fixed_schedule {
            Some(schedule) => Some(
                common
                    .requests
                    .map_or(schedule.requests, |cap| cap.min(schedule.requests)),
            ),
            None => common.requests.filter(|requests| *requests > 0),
        };
        ensure!(
            !(common.sessions.is_some_and(PhaseSessions::is_all)
                && facts.corpus.is_some_and(|corpus| {
                    !aiperf_workloads::dataset::sampler::supports_full_pass_sampling(
                        &corpus.sampling_strategy,
                    )
                })),
            "Phase '{name}' sets sessions: all (one full pass over every conversation), but the \
             sampling strategy cannot guarantee coverage. Random sampling and custom strategies \
             can repeat some conversations and skip others. Use --dataset-sampling-strategy \
             sequential or shuffle, or bound the run with --num-conversations (sessions: N in YAML)."
        );
        let full_pass_count = if is_graph && common.sessions.is_some_and(PhaseSessions::is_all) {
            facts
                .corpus
                .and_then(|corpus| corpus.graph.as_ref())
                .and_then(|graph| graph.full_pass_root_counts.get(&index).copied())
                .map(|count| count as u64)
        } else {
            facts.corpus.map(|corpus| corpus.sampleable_capacity as u64)
        };
        let sessions = match &fixed_schedule {
            Some(schedule) => Some(schedule.sessions),
            None => common
                .sessions
                .and_then(|sessions| sessions.resolve(full_pass_count))
                .filter(|sessions| *sessions > 0),
        };
        let duration_ns = common
            .duration
            .filter(|duration| duration.is_finite() && *duration > 0.0)
            .map(|duration| (duration * 1e9).round() as i64);
        // The loop drives the one profiling phase and ends when every lane
        // passed its slice, so that is its bound; the single-process
        // preparation refuses every other phase shape before this runs.
        let phase_graph_loop = graph_loop.clone().filter(|_| {
            aiperf_core::config::model::phase::semantic_phase_role(
                &common.name,
                common.kind,
                common.exclude_from_results,
            ) != aiperf_core::config::model::phase::PhaseRole::Warmup
        });
        if let Some(loop_facts) = phase_graph_loop.as_ref() {
            ensure!(
                is_graph
                    && matches!(
                        phase.kind,
                        aiperf_core::config::model::phase::PhaseKind::Concurrency { .. }
                    )
                    && concurrency.and_then(|cap| usize::try_from(cap).ok())
                        == Some(loop_facts.primed_lanes.len())
                    && common.adaptive_scale.is_none(),
                "the agentperf-v2 graph loop runs one concurrency phase with one slot per loop \
                 lane ({} lanes) and no adaptive_scale; phase {name:?} does not match",
                loop_facts.primed_lanes.len()
            );
        }
        ensure!(
            phase_graph_loop.is_some()
                || graph_directive
                || requests.is_some()
                || sessions.is_some()
                || duration_ns.is_some(),
            "controller-owned routing requires a positive `requests`, `sessions`, or `duration` \
             bound on phase {name:?}: the controller owns the whole run's budget, and an \
             unbounded phase would never reach its boundary"
        );
        let mut prefill_concurrency = common
            .prefill_concurrency
            .filter(|cap| *cap > 0)
            .map(|cap| cap as usize);
        if is_graph
            && !graph_directive
            && let Some(spec) = common.adaptive_scale.as_ref()
            && ((spec.control_variable.eq_ignore_ascii_case("concurrency")
                && concurrency.is_none())
                || (spec
                    .control_variable
                    .eq_ignore_ascii_case("prefill_concurrency")
                    && prefill_concurrency.is_none()))
        {
            let minimum = number_field(&spec.minimum, name, "minimum")?.trunc();
            ensure!(
                (1.0..=f64::from(u32::MAX)).contains(&minimum),
                "graph adaptive minimum must fit positive u32 slots"
            );
            if spec.control_variable.eq_ignore_ascii_case("concurrency") {
                concurrency = Some(minimum as u32);
            } else {
                prefill_concurrency = Some(minimum as usize);
            }
        }
        // Only a positive, finite rate paces; `Concurrency` phases have no
        // authored rate and issue as fast as their cap allows.
        let rate_per_sec = rate.filter(|rate| rate.is_finite() && *rate > 0.0);
        let ramp_root = run_rng_root(effective_seed);
        let concurrency_ramp = common
            .concurrency_ramp
            .as_ref()
            .map(|ramp| issuer_ramp(ramp, ramp_root, name, "concurrency_ramp"))
            .transpose()?;
        let prefill_ramp = common
            .prefill_ramp
            .as_ref()
            .map(|ramp| issuer_ramp(ramp, ramp_root, name, "prefill_ramp"))
            .transpose()?;
        let rate_ramp = common
            .rate_ramp
            .as_ref()
            .map(|ramp| issuer_ramp(ramp, ramp_root, name, "rate_ramp"))
            .transpose()?;
        // Each actuator needs the handle it actuates. These are the same
        // preconditions the local scheduled path enforces when it constructs
        // the equivalent driver ("concurrency_ramp requires a concurrency
        // target", "rate_ramp requires a rate phase"); checking them here means
        // an unsatisfiable authored run is refused before a worker group is
        // launched rather than failing mid-phase at the controller.
        ensure!(
            concurrency_ramp.is_none() || concurrency.is_some_and(|cap| cap > 0),
            "phase {name:?} authors a concurrency_ramp but no concurrency cap for it to ramp \
             toward (must be a positive value, not {concurrency:?})"
        );
        ensure!(
            prefill_ramp.is_none() || prefill_concurrency.is_some(),
            "phase {name:?} authors a prefill_ramp but no positive prefill_concurrency cap for it \
             to ramp toward"
        );
        ensure!(
            (rate_ramp.is_none() && common.rate_series.is_none()) || rate_per_sec.is_some(),
            "phase {name:?} authors a rate_ramp or rate_series but has no authored request rate: \
             a {pattern:?} phase's arrival timing is bounded by its concurrency cap, not by a \
             rate an actuator could retarget"
        );
        let rate_series = common
            .rate_series
            .as_ref()
            .map(|series| {
                RateSeriesSchedule::new(series.points.iter().map(|point| (point.time_s, point.qps)))
                    .with_context(|| {
                        format!("controller-owned routing rejected phase {name:?}'s rate_series")
                    })
            })
            .transpose()?;
        // Graph feedback and node actuation travel on this lane; special warmup
        // work is an autonomous directive with a finalized-frontier barrier.
        // A `user_centric` phase's population, resolved here so the issuer never
        // re-reads the authored config. Every refusal below names the authored
        // field that is wrong: these are checked before any worker group is
        // launched, because a failure after that point would arrive with load
        // already running.
        let user_centric = match authored_population {
            None => None,
            Some((users, rate)) => {
                ensure!(
                    users > 0,
                    "phase {name:?} authors a user_centric population of {users} users; it must be \
                     positive"
                );
                ensure!(
                    users <= MAX_USER_CENTRIC_POPULATION,
                    "phase {name:?} authors a user_centric population of {users} users, past the \
                     {MAX_USER_CENTRIC_POPULATION}-user sanity ceiling: the controller simulates \
                     every seeded user in one process, and a run this large is almost certainly a \
                     misauthored config rather than an intended population"
                );
                ensure!(
                    rate.is_finite() && rate > 0.0,
                    "phase {name:?}'s user_centric rate must be positive and finite, got {rate}"
                );
                // User cadence has no rate actuator. Prefill admission,
                // including its ramp, uses the same per-credit pool for every
                // phase shape and releases on the first-token report.
                ensure!(
                    common.rate_ramp.is_none() && common.rate_series.is_none(),
                    "phase {name:?} is user_centric: its cadence is set by `users`/`rate`, not by \
                     an arrival rate, so a rate_ramp or rate_series has nothing to retarget"
                );
                // A user_centric `concurrency` is a SESSION pool: a slot is
                // taken at a user's first turn and held until its last, as the
                // local workload holds it. The population cursor enforces it
                // (`SessionAdmission`) over the phase's concurrency actuator
                // cell, which a `concurrency_ramp` drives exactly as it drives
                // the local pool; the issuer's per-credit cap over that same
                // cell never binds tighter, since a held session has at most
                // one turn in flight.
                let counts = facts
                    .corpus
                    .and_then(|corpus| corpus.turns_by_draw_position.as_ref())
                    .filter(|counts| !counts.is_empty())
                    .ok_or_else(|| {
                        anyhow!(
                            "controller-owned routing needs this run's per-conversation turn \
                             counts to seed phase {name:?}'s user_centric population: every \
                             seeded user's virtual age and turn cap is derived from the corpus's \
                             mean session length, and this run did not resolve one"
                        )
                    })?;
                // The same mean the local path computes over its draw corpus,
                // and the same `round_ties_even`, so both sides derive the same
                // `session_lifetime` and therefore the same seeded population.
                let average =
                    counts.iter().map(|turns| f64::from(*turns)).sum::<f64>() / counts.len() as f64;
                let average_turns = average.round_ties_even() as usize;
                ensure!(
                    average_turns >= 2,
                    "phase {name:?} is user_centric, which requires multi-turn conversations \
                     (average turns >= 2); this run's corpus averages {average}"
                );
                // With an adaptive users controller the population starts at the
                // controller's own floor, not the authored `users` -- otherwise
                // the run's first assessment windows are spent walking back down
                // to a minimum the operator already declared.
                let initial_users = match common
                    .adaptive_scale
                    .as_ref()
                    .filter(|spec| spec.control_variable.eq_ignore_ascii_case("users"))
                {
                    Some(spec) => number_field(&spec.minimum, name, "minimum")?
                        .trunc()
                        .max(1.0) as usize,
                    None => users as usize,
                };
                Some(UserCentricShape {
                    users: initial_users,
                    request_rate: rate,
                    average_turns,
                })
            }
        };
        // Lowered for every authored `adaptive_scale`, a warmup directive's
        // included. The credit-driven fields above are dropped for a directive
        // because it issues no credits, but `adaptive_scale` is not one of
        // them: `issuer_adaptive` refuses it on a warmup phase, and so does the
        // worker group's own `graph_adaptive_config`
        // (`crate::phase::execute::ramp_adaptive`'s `adaptive_run_config`) when it
        // validates and prepares the phase. A
        // filter here would therefore admit a run this issuer cannot drive and
        // that every worker group refuses anyway -- after admission and after
        // the groups were launched, instead of at admission naming the authored
        // field.
        let adaptive = common
            .adaptive_scale
            .as_ref()
            .map(|spec| {
                issuer_adaptive(
                    spec,
                    run,
                    common,
                    index,
                    // The controller's phase list is the authored one in
                    // authored order, so the profiling index is the count of
                    // result-bearing phases ahead of this one — the same
                    // derivation the local path performs over the same list.
                    (!common.exclude_from_results).then(|| {
                        authored[..index]
                            .iter()
                            .filter(|phase| !phase.common.exclude_from_results)
                            .count()
                    }),
                    concurrency,
                    prefill_concurrency,
                    rate_per_sec,
                    user_centric.is_some(),
                )
            })
            .transpose()?;
        phases.push(IssuerPhase {
            seamless_to_next: authored
                .get(index + 1)
                .is_some_and(|next| next.common.seamless),
            name: common.name.clone(),
            is_warmup: aiperf_core::config::model::phase::semantic_phase_role(
                &common.name,
                common.kind,
                common.exclude_from_results,
            ) == aiperf_core::config::model::phase::PhaseRole::Warmup,
            profiling: aiperf_core::config::model::phase::semantic_phase_role(
                name,
                common.kind,
                common.exclude_from_results,
            ) == aiperf_core::config::model::phase::PhaseRole::Profiling,
            graph_mode: is_graph.then_some(if graph_directive {
                super::super::graph_phase_control::GraphPhaseMode::WarmupDirective
            } else {
                super::super::graph_phase_control::GraphPhaseMode::TraceCredits
            }),
            graph_artifact_dir: is_graph.then(|| run.artifact_dir.clone()),
            requests: if graph_directive { None } else { requests },
            sessions: if graph_directive { None } else { sessions },
            full_pass: common
                .sessions
                .is_some_and(PhaseSessions::is_all)
                .then(|| name.to_owned()),
            duration_ns: if graph_directive { None } else { duration_ns },
            concurrency: concurrency.map(|cap| cap as usize),
            prefill_concurrency,
            rate_per_sec: if graph_directive { None } else { rate_per_sec },
            arrival: ArrivalShape {
                pattern,
                smoothness,
                rng_root: run_rng_root(effective_seed),
            },
            concurrency_ramp: if graph_directive {
                None
            } else {
                concurrency_ramp
            },
            prefill_ramp: if graph_directive { None } else { prefill_ramp },
            rate_ramp: if graph_directive { None } else { rate_ramp },
            rate_series: if graph_directive { None } else { rate_series },
            adaptive,
            user_centric,
            fixed_schedule,
            graph_loop: phase_graph_loop,
        });
    }

    // The loop's WARMUP phase is not authored: the single-process runtime
    // composes it ahead of the authored profiling phase so priming drains
    // outside the measured window. The controller drives the same pair, so it
    // derives the warmup from the profiling phase's shape with the plan's
    // primer count as its only bound. Both phases carry the loop facts: the
    // WARMUP cursor yields every lane's primer, PROFILING reopens the same
    // lane frontier.
    if let Some(loop_facts) = graph_loop.as_ref() {
        ensure!(
            phases.len() == 1,
            "the agentperf-v2 loop lowers one profiling phase; controller-owned routing admitted \
             {}",
            phases.len()
        );
        let profiling = phases
            .first()
            .cloned()
            .ok_or_else(|| anyhow!("the agentperf-v2 loop has no profiling phase to prime for"))?;
        let mut warmup = profiling.clone();
        warmup.name = "warmup".to_owned();
        warmup.is_warmup = true;
        warmup.profiling = false;
        // The local DTO counts actual primer requests; this issuer bounds
        // primer credits, one per primed lane even when that credit contains
        // several independent chains. An empty warmup stays unbounded because
        // zero is not a valid request/credit bound and its source is already
        // empty. Other cleared fields are the activation-stage equivalents of
        // `graph_loop_phases`, not a second, independent warmup policy.
        let primer_credits = u64::try_from(
            loop_facts
                .primed_lanes
                .iter()
                .filter(|primed| **primed)
                .count(),
        )
        .context("the agentperf-v2 loop's primed lane count exceeds the issuer's credit bound")?;
        warmup.requests = (primer_credits > 0).then_some(primer_credits);
        warmup.sessions = None;
        warmup.duration_ns = None;
        warmup.rate_per_sec = None;
        warmup.concurrency_ramp = None;
        warmup.prefill_ramp = None;
        warmup.rate_ramp = None;
        warmup.rate_series = None;
        warmup.adaptive = None;
        warmup.user_centric = None;
        warmup.fixed_schedule = None;
        phases.insert(0, warmup);
    }

    // Last, so a run refused for an unsupported *phase* shape says so rather
    // than blaming a turn-count derivation it never needed. A `sessions`-bounded
    // phase also sets `is_multi_turn`, so such a run reaches the multi-turn
    // reproduction contract below and is admitted only if it satisfies it.
    //
    // A graph run never reaches it. `is_multi_turn` is true for any
    // `sessions`-bounded phase, and a distributed graph phase is *required* to
    // carry `sessions` or `duration` — but a graph root is one whole trace, not
    // a conversation with turns, so its every credit is single-turn by
    // construction and the uniform cursor is exactly right. Deriving a turn
    // vector for it would refuse the run for a seed and a sampler that decide
    // nothing here.
    let turns_by_conversation = (facts.is_multi_turn && !is_graph)
        .then(|| multi_turn_counts(facts, conversations))
        .transpose()?;

    // `is_multi_turn` is a conservative, authored-config predicate
    // (`dataset_is_single_turn`'s whitelist) computed independently of the
    // corpus this function just resolved. If it under-called -- a
    // whitelisted "single-turn" format that actually composed multi-turn
    // conversations -- the uniform cursor below would silently stamp every
    // continuation `is_final_turn = true` after its first turn, corrupting
    // the run's data rather than crashing it. A real turn-count
    // vector is available whenever the corpus resolved one, so cross-checking
    // it against the predicate is nearly free and catches exactly that
    // false-negative before it can matter.
    if !facts.is_multi_turn
        && let Some(corpus) = facts.corpus
        && let Some(counts) = corpus.turns_by_draw_position.as_ref()
        && counts.iter().any(|&count| count > 1)
    {
        bail!(
            "controller-owned routing (`dispatch: centralized`) composed a corpus with a \
             conversation carrying more than one turn, but this run's authored dataset was not \
             classified as multi-turn -- refusing rather than silently truncating every such \
             conversation to its first turn"
        );
    }

    // The controller owns the run's one sampler; a whole-trace graph worker
    // group draws its own template from the dispatch ordinal instead.
    let draw = match facts.corpus.filter(|_| !is_graph) {
        Some(corpus) => {
            CorpusDrawPlan::for_strategy(&corpus.sampling_strategy, corpus.sampler_root)?
        }
        None => CorpusDrawPlan::Position,
    };

    if let Some(markers) = facts
        .corpus
        .filter(|_| !is_graph)
        .and_then(|corpus| corpus.cache_bust.as_ref())
    {
        ensure!(
            u64::try_from(markers.conversation_ids.len()).ok() == Some(conversations),
            "controller marker ids do not match the admitted corpus"
        );
    }

    // Peer plans are deliberately NOT derived here: this function sees the
    // controller's UNPARTITIONED run, whose global worker width is no member's
    // width. Each member's plan is derived from its own typed partition at
    // launch (`ControllerRoutingPlan::member_peer_plan`) and bound to the
    // issuer at spawn.
    Ok(ControllerRoutingPlan::ControllerOwned {
        phases,
        worker_group_count: facts.worker_group_count,
        conversations,
        turns_by_conversation,
        draw,
        cache_bust: facts
            .corpus
            .filter(|_| !is_graph)
            .and_then(|corpus| corpus.cache_bust.clone()),
    })
}

/// Resolve the per-draw-position turn counts a multi-turn run's cursor needs,
/// or explain exactly which condition of the reproduction contract this run
/// fails.
///
/// Every refusal here names the offending property rather than "multi-turn is
/// unsupported".
fn multi_turn_counts(facts: RoutingAdmissionFacts<'_>, conversations: u64) -> Result<Vec<u32>> {
    let corpus = facts.corpus.ok_or_else(|| {
        anyhow::anyhow!("multi-turn routing requires the corpus its capacity was resolved from")
    })?;
    // The controller composed this corpus with the run's effective seed (the
    // authored one, or the shared one `resolve_distributed_seed` derives for
    // every worker group's envelope), so a seeded composition matches what the
    // worker groups execute whether or not the author gave a seed. The counts
    // are indexed by sampleable-corpus index, which is what the controller's
    // own sampler draws and the worker groups resolve, under every strategy.
    let counts = corpus.turns_by_draw_position.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "controller-owned routing (`dispatch: centralized`) could not derive per-conversation \
             turn counts for this multi-turn run: a phase narrows the resident corpus before its \
             source is built (an authored fixed schedule), so one draw position does not name one \
             conversation across the run"
        )
    })?;
    ensure!(
        counts.len() as u64 == conversations,
        "controller-owned routing derived {} per-conversation turn count(s) for a corpus of {} \
         sampleable conversation(s); the cursor would name positions it has no length for",
        counts.len(),
        conversations
    );
    Ok(counts.clone())
}

/// A controller-authored recorded-agent replay plan is a placement contract.
///
/// Before START the controller tells each worker group which trace instances
/// it will execute (`planned_replay_traces`) and, at finalization, requires
/// each group's terminal evidence to name exactly that set. Under
/// controller-owned routing the worker group executing a graph credit names
/// its instance from the phase-local `phase_credit_index`, so pinning each
/// credit's logical phase ordinal to the plan's owner makes placement and the
/// authored assignment agree by construction. Least-loaded placement cannot:
/// it breaks idle ties by each group's registration tick, so which group runs
/// which instance would follow the credit-lane registration race.
impl super::router::CreditPlacementPolicy
    for aiperf_workloads::input::graph_input::RecordedAgentWorkerGroupAssignmentPlan
{
    fn pinned_worker_group(
        &self,
        issue: &super::router::IssueCredit,
        worker_group_count: u32,
    ) -> Option<u32> {
        self.worker_group_for_ordinal(issue.phase_credit_index, worker_group_count)
    }
}

/// Immediate controller notice for one liveness-evicted worker group. The
/// issuer's final outcome remains authoritative; this earlier signal releases
/// surviving workers' warmup and collection barriers while the run continues.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IssuerEvictionNotice {
    pub(crate) worker_group_id: u32,
    pub(crate) placed: u64,
    pub(crate) is_idle: bool,
}

type ControllerIssuerFuture =
    Pin<Box<dyn Future<Output = Result<(IssuerOutcome, Option<IssuerNoMoreWorkCertificate>)>>>>;

/// Build and activate this run's controller-owned credit issuer, or a
/// permanently-pending future for an autonomous run.
///
/// The structural safety properties below hold by construction:
///
/// - the `Autonomous` arm is a bare [`std::future::pending`], which never
///   resolves and therefore can never affect the caller's `select!`
///   regardless of anything else in this function;
/// - [`crate::distributed::VeloControllerTransport::take_credit_lane`] is
///   called *only* inside the `ControllerOwned` arm, so an autonomous run
///   never touches the credit lane at all;
/// - the `match routing { .. }` is exhaustive over
///   [`ControllerRoutingPlan`]'s two variants, not an `if let`, so a future
///   third variant fails to compile here rather than silently falling
///   through to autonomous behavior.
///
/// Called *after* the run's START transition, because a worker group
/// reports its credit lane up only once its own execution reaches the
/// first phase's workload — and the returned future is meant to run
/// CONCURRENTLY with the caller's terminal-partition collect loop, not
/// before it: both are live for the whole run, the issuer placing credits
/// while worker groups are shipping heartbeats and (at the end) their
/// terminal partitions.
///
/// A liveness policy IS installed (see [`crate::distributed::controller::credit_liveness_policy`]),
/// so a worker group that goes silent is evicted and named rather than
/// stranding the issuer on an event that cannot arrive. Without it the only
/// backstop is the caller's own whole-run `collect_timeout`, which says
/// nothing about which group died.
///
/// # Why the future resolves to the [`IssuerOutcome`]
///
/// Successful completion also carries an optional
/// [`IssuerNoMoreWorkCertificate`], minted only by consuming the supported
/// ordinary issuer after proved final closure. Future readiness and balanced
/// counters alone are not this proof. Graph/agentic ownership yields no
/// certificate; the autonomous branch has no issuer and remains pending.
///
/// The eviction the liveness policy performs is accounted entirely inside the
/// issuer, but the consequence lands on the *caller*: an evicted worker group
/// never ships the terminal partition the caller's collect barrier is waiting
/// for. Yielding the outcome — specifically
/// [`IssuerOutcome::evicted_worker_groups`] and
/// [`IssuerOutcome::placements`] — is what lets the caller excuse that group
/// from its barrier and say, in the run's own output, exactly how much work
/// went missing with it. A shared `Cell` read after the `select!` arm fires
/// would carry the same data with a strictly weaker guarantee: nothing in the
/// type system would stop a caller from reading it before the issuer finished
/// writing it, whereas the future's output cannot exist until the issuer is
/// done. The `?`-propagation on issuer failure is unchanged — the error arm
/// still carries the same `anyhow::Error`. An immediate eviction notice also
/// reaches the controller while warmup barriers are live, so surviving workers
/// do not wait for this final outcome before being released.
///
/// `peer_plans` carries one admitted peer plan per worker group, each derived
/// from that member's OWN typed partitioned run through
/// [`ControllerRoutingPlan::member_peer_plan`] — never from the controller's
/// unpartitioned run, whose global width is no member's width. The
/// `Autonomous` arm binds no issuer and ignores it.
///
/// `replaced_incarnations` is the admission-published queue of fenced-out
/// worker group incarnations: the issuer drains it on its credit lane so a
/// re-admitted successor's displaced predecessor has every held credit failed
/// fast instead of pinning the phase on liveness silence the live successor's
/// heartbeats would never produce.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_controller_issuer(
    routing: &ControllerRoutingPlan,
    transport: &mut crate::distributed::VeloControllerTransport,
    worker_group_count: u32,
    placement: Box<dyn super::router::CreditPlacementPolicy>,
    adaptive_live: Option<crate::phase::execute::adaptive_live::AdaptiveLivePublisher>,
    peer_plans: Vec<CreditPeerPlan>,
    replaced_incarnations: crate::distributed::run_admission::ReplacedIncarnations,
    eviction_notifications: tokio::sync::mpsc::UnboundedSender<IssuerEvictionNotice>,
    warmup_metrics_subscription: Option<crate::distributed::phaser::PhaserSubscription>,
    warmup_metrics_cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<ControllerIssuerFuture> {
    Ok(match routing {
        ControllerRoutingPlan::Autonomous => Box::pin(std::future::pending()),
        ControllerRoutingPlan::ControllerOwned {
            phases,
            conversations,
            turns_by_conversation,
            draw,
            cache_bust,
            ..
        } => {
            use super::issuer::{
                ControllerCorpus, ControllerCreditIssuer, CorpusConversationCursor,
                CorpusTurnCounts,
            };
            use super::protocol::ShutdownReason;
            use super::router::ControllerCreditRouter;
            use super::transport::ControllerCreditDispatcher;

            // One plan per member, each derived from that member's own typed
            // partition: anything else means the launch loop and this spawn
            // disagree about the topology.
            ensure!(
                peer_plans.len() == worker_group_count as usize,
                "controller-owned routing binds one admitted peer plan per worker group: \
                 got {} plan(s) for a topology of {worker_group_count}",
                peer_plans.len(),
            );
            let (sink, source) = transport.take_credit_lane().context(
                "controller-owned routing requires this run's credit lane, which was \
                 already taken",
            )?;
            let (sink, mut source) =
                super::transport::offered::lane(sink, source, worker_group_count);
            let clock: Rc<dyn Clock> = RealClock::from_anchor(RealClockAnchor::now());
            // Pair this issuer's monotonic timeline with the wall clock once, so
            // every dispatch can name its routing instant in UTC. That is the
            // only cross-host clock signal the credit lane carries; a failure to
            // calibrate leaves it absent and worker groups apply no correction,
            // which is the honest state rather than a guessed instant — but it
            // is worth a diagnostic, because every record in the run then
            // exports the pre-correction stamp.
            let utc_anchor = match clock.capture_utc_anchor(None, 1_000_000_000) {
                Ok(anchor) => Some(anchor),
                Err(error) => {
                    tracing::warn!(
                        component = "distributed_credit",
                        worker_group_count,
                        "cross-host clock-offset correction disabled: the controller could \
                         not anchor its issuer timeline to UTC ({error}); every dispatch \
                         will carry no wall-clock issue instant"
                    );
                    None
                }
            };
            let dispatcher = ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(worker_group_count, clock.clone())
                    .with_placement(placement)
                    .with_utc_anchor(utc_anchor),
                sink,
            );
            // A multi-turn run carries the corpus's real per-conversation turn
            // counts; a single-turn one keeps the uniform shape, which
            // allocates nothing even over a corpus of millions. The run-wide
            // cursor and any `user_centric` population share one corpus and
            // one draw stream, exactly as a local run shares its run-scoped
            // sampler across phases.
            let corpus = ControllerCorpus::new(
                Rc::new(match turns_by_conversation {
                    Some(turns) => CorpusTurnCounts::per_conversation(turns.clone()),
                    None => CorpusTurnCounts::uniform(*conversations, 1),
                }),
                draw.build(*conversations)?,
            )
            .with_cache_bust(cache_bust.as_ref())?;
            let cursor = CorpusConversationCursor::over(corpus.clone());
            let mut issuer = ControllerCreditIssuer::new(dispatcher, cursor, clock)
                .with_utc_anchor(utc_anchor)
                .with_corpus(corpus)
                .with_peer_plans(peer_plans)
                .with_replaced_incarnations(replaced_incarnations)
                .with_eviction_notifications(eviction_notifications);
            if let Some(subscription) = warmup_metrics_subscription {
                issuer = issuer.with_warmup_metrics_barrier(subscription);
            }
            if let Some(cancellation) = warmup_metrics_cancellation {
                issuer = issuer.with_warmup_metrics_cancellation(cancellation);
            }
            if phases.iter().any(|phase| phase.graph_mode.is_some()) {
                issuer = issuer.with_graph_control()?;
            }
            let liveness = crate::distributed::controller::credit_liveness_policy();
            if let Some(policy) = liveness {
                issuer = issuer.with_liveness(policy);
            }
            if let Some(live) = adaptive_live {
                issuer = issuer.with_adaptive_live(live);
            }
            let phases = phases.clone();
            let registration_deadline_ns =
                crate::distributed::controller::collect_timeout().as_nanos() as i64;
            tracing::info!(
                worker_group_count,
                conversations,
                // The corpus's own turn counts, not an assumed uniform
                // one: `0` here means this run was certified
                // single-turn at admission.
                multi_turn_conversations = turns_by_conversation
                    .as_ref()
                    .map_or(0, |turns| turns.iter().filter(|turns| **turns > 1).count()),
                phases = phases.len(),
                liveness_timeout_secs = liveness.map(|policy| policy.timeout_ns / 1_000_000_000),
                "controller-owned routing: this controller issues every credit \
                 (liveness timeout override / disable: \
                 AIPERF_DISTRIBUTED_CREDIT_LIVENESS_TIMEOUT_SECS, 0 disables eviction)"
            );
            Box::pin(async move {
                let outcome = async {
                    issuer
                        .await_worker_groups(
                            &mut source,
                            worker_group_count,
                            registration_deadline_ns,
                        )
                        .await?;
                    issuer.run(&mut source, &phases).await
                }
                .await;
                // Retire every group on BOTH paths: on success this is
                // the run's normal drain, and on failure it is what
                // stops worker groups generating load for a run the
                // controller has already given up on.
                let reason = match (&outcome, source.submission_failure()) {
                    (Ok(_), None) => ShutdownReason::RunComplete,
                    _ => ShutdownReason::ControllerFailure,
                };
                let (final_outcome, certificate) = issuer.finish_issuing(&mut source, reason).await;
                let outcome = outcome
                    .map_err(|error| anyhow!("controller-owned credit issuance failed: {error}"))?;
                if let Some(error) = source.submission_failure() {
                    return Err(anyhow!(
                        "controller-owned credit submission failed: {error}"
                    ));
                }
                tracing::info!(
                    issued = outcome.issued,
                    settled = final_outcome.settled(),
                    normal = final_outcome.terminals.normal,
                    failed = final_outcome.terminals.failed,
                    worker_loss = final_outcome.terminals.worker_loss,
                    placements = ?final_outcome.placements,
                    evicted_worker_groups = ?final_outcome.evicted_worker_groups,
                    "controller-owned routing completed every phase"
                );
                // The shutdown outcome, not the loop's: it is the same ledger
                // plus the terminals the final retirement minted, so the
                // caller's excusal sees every eviction including one the
                // sweep performed on the last pass.
                Ok((final_outcome, certificate))
            })
        }
        ControllerRoutingPlan::ControllerOwnedAgentic {
            phases, execution, ..
        } => spawn_agentic_issuer(
            phases.clone(),
            execution,
            transport,
            worker_group_count,
            placement,
            peer_plans,
            replaced_incarnations,
            eviction_notifications,
            warmup_metrics_subscription,
            warmup_metrics_cancellation,
        )?,
    })
}

/// Spawn the controller's agentic driver and the issuer that routes its nodes,
/// as one future that completes when both have finished every phase.
///
/// The driver runs the lowered phases exactly as a single-process run would;
/// the issuer places each node it issues, relays every settlement back, and
/// broadcasts each phase boundary once the driver's phase has settled. Either
/// side failing fails the run and retires every worker group.
#[allow(clippy::too_many_arguments)]
fn spawn_agentic_issuer(
    phases: Vec<IssuerPhase>,
    execution: &crate::kernel::distributed_hooks::DistributedAgenticExecution,
    transport: &mut crate::distributed::VeloControllerTransport,
    worker_group_count: u32,
    placement: Box<dyn super::router::CreditPlacementPolicy>,
    peer_plans: Vec<CreditPeerPlan>,
    replaced_incarnations: crate::distributed::run_admission::ReplacedIncarnations,
    eviction_notifications: tokio::sync::mpsc::UnboundedSender<IssuerEvictionNotice>,
    warmup_metrics_subscription: Option<crate::distributed::phaser::PhaserSubscription>,
    warmup_metrics_cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<ControllerIssuerFuture> {
    use super::super::agentic_routing::{AgenticRelayCursor, agentic_link};
    use super::issuer::{ControllerCreditIssuer, CreditIssuerError};
    use super::protocol::ShutdownReason;
    use super::router::ControllerCreditRouter;
    use super::transport::ControllerCreditDispatcher;
    use crate::phase::agentic_replay::controller::{
        ControllerAgenticInputs, run_controller_agentic_phases,
    };

    ensure!(
        peer_plans.len() == worker_group_count as usize,
        "controller-owned agentic routing binds one admitted peer plan per worker group: got \
         {} plan(s) for a topology of {worker_group_count}",
        peer_plans.len(),
    );
    let phase_count = u32::try_from(phases.len()).context("agentic phase count exceeds u32")?;
    let inputs = execution.take::<ControllerAgenticInputs>().context(
        "controller-owned agentic routing needs the controller's prepared agentic lowering, \
         which was already taken or is of the wrong type",
    )?;
    let (sink, source) = transport.take_credit_lane().context(
        "controller-owned agentic routing requires this run's credit lane, which was already \
         taken",
    )?;
    let (sink, mut source) = super::transport::offered::lane(sink, source, worker_group_count);
    let clock: Rc<dyn Clock> = RealClock::from_anchor(RealClockAnchor::now());
    let utc_anchor = match clock.capture_utc_anchor(None, 1_000_000_000) {
        Ok(anchor) => Some(anchor),
        Err(error) => {
            tracing::warn!(
                component = "distributed_credit",
                worker_group_count,
                "cross-host clock-offset correction disabled: the controller could not anchor \
                 its issuer timeline to UTC ({error})"
            );
            None
        }
    };
    let dispatcher = ControllerCreditDispatcher::new(
        ControllerCreditRouter::new(worker_group_count, clock.clone())
            .with_placement(placement)
            .with_utc_anchor(utc_anchor),
        sink,
    );
    let (bridge, mut link) = agentic_link(clock.clone());
    let mut issuer = ControllerCreditIssuer::new(
        dispatcher,
        AgenticRelayCursor::new(link.settlements.clone()),
        clock.clone(),
    )
    .with_utc_anchor(utc_anchor)
    .with_peer_plans(peer_plans)
    .with_replaced_incarnations(replaced_incarnations)
    .with_eviction_notifications(eviction_notifications);
    if let Some(subscription) = warmup_metrics_subscription {
        issuer = issuer.with_warmup_metrics_barrier(subscription);
    }
    if let Some(cancellation) = warmup_metrics_cancellation {
        issuer = issuer.with_warmup_metrics_cancellation(cancellation);
    }
    let liveness = crate::distributed::controller::credit_liveness_policy();
    if let Some(policy) = liveness {
        issuer = issuer.with_liveness(policy);
    }
    let registration_deadline_ns =
        crate::distributed::controller::collect_timeout().as_nanos() as i64;
    tracing::info!(
        worker_group_count,
        phases = phase_count,
        "controller-owned agentic routing: this controller drives agentic_replay and routes \
         every turn as a node credit"
    );
    Ok(Box::pin(async move {
        let outcome: Result<IssuerOutcome, CreditIssuerError> = async {
            issuer
                .await_worker_groups(&mut source, worker_group_count, registration_deadline_ns)
                .await?;
            let observer = bridge.phase_observer();
            let mut driver = Box::pin(async move {
                let result = run_controller_agentic_phases(
                    &inputs,
                    clock,
                    bridge.clone() as Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher>,
                    observer,
                    bridge.phase_acknowledgements(),
                )
                .await;
                if result.is_ok() {
                    bridge.finish();
                }
                result
            });
            let mut driver_finished = false;
            let issuing = {
                let issuing = issuer.run_agentic(&mut source, &phases, &mut link);
                tokio::pin!(issuing);
                loop {
                    tokio::select! {
                        result = &mut driver, if !driver_finished => {
                            result.map_err(|error| CreditIssuerError::AgenticDriver(format!("{error:#}")))?;
                            driver_finished = true;
                        }
                        result = &mut issuing => break result,
                    }
                }
            };
            finish_agentic_driver(
                driver,
                driver_finished,
                issuing,
                issuer.outcome().clone(),
            )
            .await
        }
        .await;
        let reason = match (&outcome, source.submission_failure()) {
            (Ok(_), None) => ShutdownReason::RunComplete,
            _ => ShutdownReason::ControllerFailure,
        };
        let final_outcome = issuer.shutdown(&mut source, reason).await;
        let outcome =
            outcome.map_err(|error| anyhow!("controller-owned agentic routing failed: {error}"))?;
        if let Some(error) = source.submission_failure() {
            return Err(anyhow!(
                "controller-owned credit submission failed: {error}"
            ));
        }
        tracing::info!(
            issued = outcome.issued,
            settled = final_outcome.settled(),
            normal = final_outcome.terminals.normal,
            failed = final_outcome.terminals.failed,
            worker_loss = final_outcome.terminals.worker_loss,
            placements = ?final_outcome.placements,
            "controller-owned agentic routing completed every phase"
        );
        // Agentic driver ownership has no supported no-more-work proof yet.
        Ok((final_outcome, None))
    }))
}

/// Join a normally completing agentic driver, or drop it immediately when the
/// warmup barrier cancelled issuance. Awaiting the driver on cancellation can
/// deadlock: successor nodes are serviced by the issuer that already returned.
async fn finish_agentic_driver<F>(
    driver: F,
    driver_finished: bool,
    issuing: Result<IssuerOutcome, CreditIssuerError>,
    cancelled_outcome: IssuerOutcome,
) -> Result<IssuerOutcome, CreditIssuerError>
where
    F: std::future::Future<Output = Result<(), anyhow::Error>>,
{
    match issuing {
        Err(CreditIssuerError::Cancelled) => {
            drop(driver);
            Ok(cancelled_outcome)
        }
        Err(error) => {
            drop(driver);
            Err(error)
        }
        Ok(outcome) => {
            if !driver_finished {
                driver
                    .await
                    .map_err(|error| CreditIssuerError::AgenticDriver(format!("{error:#}")))?;
            }
            Ok(outcome)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn cancellation_drops_the_pending_agentic_driver_and_returns_the_outcome() {
        let driver = std::future::pending::<Result<(), anyhow::Error>>();
        let outcome = finish_agentic_driver(
            driver,
            false,
            Err(CreditIssuerError::Cancelled),
            IssuerOutcome::default(),
        )
        .await
        .unwrap();
        assert_eq!(outcome, IssuerOutcome::default());
    }

    #[tokio::test]
    async fn non_cancellation_errors_drop_the_pending_agentic_driver() {
        let driver = std::future::pending::<Result<(), anyhow::Error>>();
        let error = finish_agentic_driver(
            driver,
            false,
            Err(CreditIssuerError::BarrierClosed("closed".into())),
            IssuerOutcome::default(),
        )
        .await
        .unwrap_err();
        assert!(matches!(
            error,
            CreditIssuerError::BarrierClosed(message) if message == "closed"
        ));
    }

    fn run_with(
        dispatch: Option<&str>,
        workers: Option<u32>,
        phases: serde_json::Value,
    ) -> BenchmarkRun {
        let mut runtime = json!({
            "workers": workers,
            "workers_min": null,
            "worker_groups": 1,
            "ui": "none",
        });
        if let Some(dispatch) = dispatch {
            runtime["dispatch"] = json!(dispatch);
        }
        let cfg = aiperf_core::config::model::BenchmarkConfig {
            runtime: Some(serde_json::from_value(runtime).expect("runtime decodes")),
            phases: Some(serde_json::from_value(phases).expect("phases decode")),
            ..Default::default()
        };
        BenchmarkRun {
            benchmark_id: "activation".to_owned(),
            artifact_dir: std::path::PathBuf::from("/tmp/aiperf-activation"),
            cfg,
            cli_command: None,
            label: "credit activation".to_owned(),
            random_seed: Some(1),
            planned_replay_traces: std::collections::BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        }
    }

    /// A centralized run with explicit runtime topology knobs, for tests that
    /// exercise how a member's typed partition resolves them.
    fn run_with_runtime(
        workers: Option<u32>,
        workers_min: Option<u32>,
        worker_groups: u32,
        phases: serde_json::Value,
    ) -> BenchmarkRun {
        let cfg = aiperf_core::config::model::BenchmarkConfig {
            runtime: Some(
                serde_json::from_value(json!({
                    "workers": workers,
                    "workers_min": workers_min,
                    "worker_groups": worker_groups,
                    "ui": "none",
                    "dispatch": "centralized",
                }))
                .expect("runtime decodes"),
            ),
            phases: Some(serde_json::from_value(phases).expect("phases decode")),
            ..Default::default()
        };
        BenchmarkRun {
            benchmark_id: "activation".to_owned(),
            artifact_dir: std::path::PathBuf::from("/tmp/aiperf-activation"),
            cfg,
            cli_command: None,
            label: "credit activation".to_owned(),
            random_seed: Some(1),
            planned_replay_traces: std::collections::BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        }
    }

    /// Build one member's typed partition exactly as the controller's launch
    /// loop does, under controller-owned routing.
    fn member_run(
        run: &BenchmarkRun,
        worker_group_id: u32,
        worker_group_count: u32,
    ) -> BenchmarkRun {
        crate::distributed::controller::build_worker_group_run(
            run,
            crate::distributed::controller::WorkerGroupPlan {
                worker_group_id,
                worker_group_count,
                artifact_dir: std::path::PathBuf::from("/tmp/aiperf-activation/member"),
                injected_seed: None,
                planned_replay_traces: Default::default(),
                controller_owned: true,
            },
        )
        .expect("typed member run")
    }

    /// A resolved corpus of `capacity` sequential-sampled conversations whose
    /// turn counts cycle 1, 2, 3 — deliberately non-uniform, because a uniform
    /// fixture would pass even if the cursor ignored the vector entirely.
    fn corpus(capacity: usize) -> DistributedCorpusFacts {
        DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampleable_capacity: capacity,
            sampling_strategy: "sequential".to_owned(),
            turns_by_draw_position: Some((0..capacity).map(|index| index as u32 % 3 + 1).collect()),
            sampler_root: aiperf_core::rng::RngRoot::new(Some(1)),
            fixed_schedules: Vec::new(),
            phase_identities: Vec::new(),
            recorded_replay_provenance: None,
            profile_metric_coverage: Default::default(),
            agentic: None,
            authored_phase_indices: Vec::new(),
            dataset_provenance: None,
        }
    }

    /// A corpus whose every conversation genuinely has one turn, for tests
    /// exercising the `is_multi_turn: false` (uniform-cursor) path -- as
    /// opposed to [`corpus`], whose turn counts are deliberately non-uniform
    /// for the multi-turn tests that reuse it under `is_multi_turn: true`.
    fn single_turn_corpus(capacity: usize) -> DistributedCorpusFacts {
        DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampleable_capacity: capacity,
            sampling_strategy: "sequential".to_owned(),
            turns_by_draw_position: Some(vec![1; capacity]),
            sampler_root: aiperf_core::rng::RngRoot::new(Some(1)),
            fixed_schedules: Vec::new(),
            phase_identities: Vec::new(),
            recorded_replay_provenance: None,
            profile_metric_coverage: Default::default(),
            agentic: None,
            authored_phase_indices: Vec::new(),
            dataset_provenance: None,
        }
    }

    fn facts(corpus: &DistributedCorpusFacts) -> RoutingAdmissionFacts<'_> {
        RoutingAdmissionFacts {
            worker_group_count: 2,
            corpus: Some(corpus),
            is_multi_turn: false,
        }
    }

    fn two_phases() -> serde_json::Value {
        json!([
            {
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true, "seamless": false,
                "requests": 8,
                "concurrency": 4,
            },
            {
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "requests": 40,
                "rate": 12.5,
                "concurrency": 16,
            },
        ])
    }

    /// One graph-format `file` dataset, enough for
    /// [`crate::distributed::kind::DistributedRunKind::detect_run`] to classify the run.
    fn graph_dataset(format: &str) -> aiperf_core::config::model::dataset::Dataset {
        use aiperf_core::config::model::dataset::{Dataset, FileDataset, Sampling};

        Dataset::File(FileDataset {
            system_prompt: None,
            context_mode: None,
            format: Some(format.to_owned()),
            weka_nested_timestamp_basis: None,
            sampling: Sampling("sequential".into()),
            options: serde_json::Map::new(),
            path: Some("/traces.jsonl".to_owned()),
            resolved_version: None,
            resolved_sha256: None,
            entries: None,
            random_seed: None,
            osl: None,
            prompts: None,
            records: None,
            synthesis: None,
            graph: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        })
    }

    /// A minimal non-graph `file` dataset: present so a typed member run passes
    /// `build_worker_group_run`'s outer validation, inert for admission
    /// geometry.
    fn scheduled_dataset() -> aiperf_core::config::model::dataset::Dataset {
        use aiperf_core::config::model::dataset::{Dataset, FileDataset, Sampling};

        Dataset::File(FileDataset {
            system_prompt: None,
            context_mode: None,
            format: None,
            weka_nested_timestamp_basis: None,
            sampling: Sampling("sequential".into()),
            options: serde_json::Map::new(),
            path: Some("/prompts.jsonl".to_owned()),
            resolved_version: None,
            resolved_sha256: None,
            entries: None,
            random_seed: None,
            osl: None,
            prompts: None,
            records: None,
            synthesis: None,
            graph: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        })
    }

    /// A graph corpus reports no per-draw turn counts (a graph root is one
    /// whole trace, not a conversation with turns).
    fn graph_corpus(templates: usize) -> DistributedCorpusFacts {
        DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampleable_capacity: templates,
            sampling_strategy: "shuffle".to_owned(),
            turns_by_draw_position: None,
            sampler_root: aiperf_core::rng::RngRoot::new(Some(1)),
            fixed_schedules: Vec::new(),
            phase_identities: Vec::new(),
            recorded_replay_provenance: None,
            profile_metric_coverage: Default::default(),
            agentic: None,
            authored_phase_indices: Vec::new(),
            dataset_provenance: None,
        }
    }

    /// Graph phases as `controller::validate_graph_distributed_phases` already
    /// requires them: a `sessions`/`duration` bound and never a `requests` one.
    fn graph_phases() -> serde_json::Value {
        json!([
            {
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true, "seamless": false,
                "sessions": 4,
                "concurrency": 4,
            },
            {
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "sessions": 40,
                "rate": 12.5,
                "concurrency": 16,
            },
        ])
    }

    /// A distributed `source_paced` (generated_agent) run with an unset
    /// selector routes autonomously: each worker group paces its own share of
    /// the source's seeded plan, so no controller lane forces unpaced arrival.
    #[test]
    fn a_distributed_source_paced_run_routes_autonomously_when_dispatch_is_unset() {
        let phases = json!([{
            "type": "source_paced", "name": "profiling",
            "exclude_from_results": false, "seamless": false,
        }]);
        let mut run = run_with(None, Some(8), phases);
        run.cfg.runtime.as_mut().expect("runtime").worker_groups = 2;
        run.cfg.datasets = Some(vec![graph_dataset("generated_agent")]);
        let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(4)))
            .expect("source_paced routes");
        assert!(
            matches!(plan, ControllerRoutingPlan::Autonomous),
            "a distributed source_paced run must not take the controller lane"
        );
    }

    /// A graph run is ADMITTED to controller-owned routing, as a whole-trace
    /// run: the uniform single-turn cursor over the lowered template count, and
    /// no `requests` budget on any phase. Asserted across several graph formats
    /// so a change to format detection cannot silently drop one.
    #[test]
    fn a_graph_run_is_admitted_as_a_whole_trace_run() {
        for format in [
            "dag_jsonl",
            "conditional_graph",
            "agent_recording",
            "tracelab",
        ] {
            let mut run = run_with(Some("centralized"), Some(8), graph_phases());
            run.cfg.datasets = Some(vec![graph_dataset(format)]);
            let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(7)))
                .unwrap_or_else(|error| panic!("format {format:?} must be admitted: {error:#}"));
            match plan {
                ControllerRoutingPlan::ControllerOwned {
                    phases,
                    conversations,
                    turns_by_conversation,
                    draw,
                    ..
                } => {
                    assert_eq!(
                        draw,
                        CorpusDrawPlan::Position,
                        "a graph worker draws its own"
                    );
                    assert_eq!(conversations, 7, "the lowered template count is the corpus");
                    // `None` selects `CorpusConversationCursor::uniform(_, 1)`:
                    // every whole-trace credit is turn 0 and final.
                    assert_eq!(turns_by_conversation, None);
                    assert_eq!(phases.len(), 2);
                    for phase in &phases {
                        assert_eq!(phase.requests, None);
                        assert!(phase.sessions.is_some() || phase.duration_ns.is_some());
                    }
                }
                ControllerRoutingPlan::Autonomous => {
                    panic!("format {format:?} must not fall through to autonomous")
                }
                ControllerRoutingPlan::ControllerOwnedAgentic { .. } => {
                    panic!("graph format {format:?} must not route as agentic nodes")
                }
            }
        }
    }

    /// `facts` at an explicit worker-group count, with an optional corpus.
    fn facts_at(
        worker_group_count: u32,
        corpus: Option<&DistributedCorpusFacts>,
    ) -> RoutingAdmissionFacts<'_> {
        RoutingAdmissionFacts {
            worker_group_count,
            corpus,
            is_multi_turn: false,
        }
    }

    /// A `weka_trace` graph run at `worker_groups` groups under `dispatch`,
    /// with the replay engine selector left as authored.
    fn weka_run(dispatch: Option<&str>, worker_groups: u32) -> BenchmarkRun {
        let mut run = run_with(dispatch, Some(8), graph_phases());
        run.cfg.runtime.as_mut().expect("runtime").worker_groups = worker_groups;
        run.cfg.datasets = Some(vec![graph_dataset("weka_trace")]);
        run
    }

    /// A WEKA run on the native graph engine whose controller
    /// lowering resolved its whole-trace corpus is admitted to controller-owned
    /// routing for a single group and for several. Catches a regression that
    /// treats a resolved graph corpus as unresolved, or that keys the legacy
    /// refusal on the `weka_trace` format alone instead of the resolved engine.
    #[test]
    fn a_native_graph_weka_run_with_resolved_facts_is_admitted_at_any_group_count() {
        let corpus = graph_corpus(5);
        for groups in [1, 3] {
            let mut run = weka_run(Some("centralized"), groups);
            run.cfg.replay_engine = Some("graph".to_owned());
            let plan = plan_controller_owned_routing(&run, facts_at(groups, Some(&corpus)))
                .unwrap_or_else(|error| panic!("{groups} group(s) must be admitted: {error:#}"));
            let ControllerRoutingPlan::ControllerOwned {
                conversations,
                turns_by_conversation,
                worker_group_count,
                ..
            } = plan
            else {
                panic!("{groups} group(s): a centralized graph run must be controller-owned");
            };
            assert_eq!(conversations, 5, "the lowered root count is the corpus");
            assert_eq!(turns_by_conversation, None, "whole-trace credits");
            assert_eq!(worker_group_count, groups);
        }
    }

    #[test]
    fn centralized_graph_schedule_refusal_names_independent_dispatch() {
        let corpus = graph_corpus(2);
        let mut run = run_with(
            Some("centralized"),
            Some(8),
            serde_json::json!([{
                "type": "fixed_schedule", "name": "profiling",
                "exclude_from_results": false, "seamless": false, "auto_offset": true
            }]),
        );
        run.cfg.replay_engine = Some("graph".to_owned());
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        let error = plan_controller_owned_routing(&run, facts_at(1, Some(&corpus)))
            .expect_err("centralized graph replay needs controller-owned schedule facts");
        let message = format!("{error:#}");
        assert!(message.contains("replay schedule"), "{message}");
        assert!(
            message.contains("runtime.dispatch = independent"),
            "{message}"
        );
    }

    #[test]
    fn centralized_weka_and_tracelab_fixed_schedules_refuse_before_schedule_lookup() {
        for format in ["weka_trace", "tracelab"] {
            let mut run = run_with(
                Some("centralized"),
                Some(8),
                serde_json::json!([{
                    "type": "fixed_schedule", "name": "profiling",
                    "exclude_from_results": false, "seamless": false, "auto_offset": true
                }]),
            );
            run.cfg.replay_engine = Some("graph".to_owned());
            run.cfg.datasets = Some(vec![graph_dataset(format)]);
            let error = plan_controller_owned_routing(&run, facts_at(1, None))
                .expect_err("centralized recorded graph replay must refuse without corpus facts");
            let message = format!("{error:#}");
            assert!(
                message.contains("WEKA/TraceLab graph fixed_schedule")
                    && message.contains("runtime.dispatch = independent"),
                "{format}: {message}"
            );
            assert!(
                !message.contains("corpus") && !message.contains("replay schedule, which"),
                "the explicit format/dispatch predicate precedes corpus and schedule lookup: {message}"
            );

            run.cfg.runtime.as_mut().expect("runtime").dispatch =
                Some(aiperf_core::config::model::DispatchMode::Independent);
            assert!(matches!(
                plan_controller_owned_routing(&run, facts_at(1, None)),
                Ok(ControllerRoutingPlan::Autonomous)
            ));
        }
    }

    /// A legacy WEKA `agentic_replay` run (the `weka_trace` default)
    /// under a non-centralized dispatch is refused at admission, before any
    /// worker group launches, with the lowering's own "requires centralized
    /// dispatch" wording, at every group count including 1.
    #[test]
    fn a_legacy_weka_agentic_run_requires_centralized_dispatch() {
        let corpus = graph_corpus(5);
        {
            let dispatch = "independent";
            for groups in [1, 3] {
                for supplied in [None, Some(&corpus)] {
                    let run = weka_run(Some(dispatch), groups);
                    let message = format!(
                        "{:#}",
                        plan_controller_owned_routing(&run, facts_at(groups, supplied))
                            .expect_err("legacy agentic_replay requires centralized dispatch")
                    );
                    assert!(
                        message.contains(
                            "agentic_replay requires centralized dispatch \
                             (runtime.dispatch = centralized)"
                        ),
                        "{dispatch}/{groups}/{}: {message}",
                        supplied.is_some()
                    );
                }
            }
        }
    }

    /// A graph-shaped corpus that also carries the controller's agentic
    /// lowering, as `GraphWorkloadFactoryV2` reports it for a legacy run.
    fn agentic_corpus(phase_count: usize) -> DistributedCorpusFacts {
        DistributedCorpusFacts {
            agentic: Some(
                crate::kernel::distributed_hooks::DistributedAgenticCorpusFacts {
                    phase_count,
                    root_conversations: 5,
                    lowered_random_seed: Some(1),
                    execution: crate::kernel::distributed_hooks::DistributedAgenticExecution::new(
                        (),
                    ),
                },
            ),
            phase_identities: (0..phase_count)
                .map(|index| {
                    aiperf_core::model::metrics::phase_lifecycle::ConfiguredPhaseIdentity {
                        name: if index == 0 {
                            "warmup".to_owned()
                        } else {
                            format!("profiling-{index}")
                        },
                        kind: if index == 0 {
                            aiperf_core::model::metrics::Phase::Warmup
                        } else {
                            aiperf_core::model::metrics::Phase::Profiling
                        },
                    }
                })
                .collect(),
            ..graph_corpus(5)
        }
    }

    /// A centralized (explicit or unset, which resolves to
    /// centralized) legacy WEKA `agentic_replay` run is admitted as node-level
    /// agentic routing — one issuer phase per lowered phase — and is never
    /// admitted onto the whole-trace graph credit path, even though its
    /// corpus facts also carry a graph shape that would admit a `weka_trace`
    /// graph run. This is the regression the node-credit design exists to
    /// prevent: a worker handed a whole trace it cannot execute.
    #[test]
    fn a_centralized_legacy_weka_agentic_run_is_routed_as_agentic_nodes_never_graph_credits() {
        let corpus = agentic_corpus(2);
        for dispatch in [None, Some("centralized")] {
            for groups in [1, 3] {
                let run = weka_run(dispatch, groups);
                let plan = plan_controller_owned_routing(&run, facts_at(groups, Some(&corpus)))
                    .unwrap_or_else(|error| panic!("{dispatch:?}/{groups}: {error:#}"));
                match plan {
                    ControllerRoutingPlan::ControllerOwnedAgentic {
                        phases,
                        worker_group_count,
                        ..
                    } => {
                        assert_eq!(phases.len(), 2, "one issuer phase per lowered phase");
                        assert_eq!(phases[0].name, "warmup");
                        assert!(phases[0].is_warmup);
                        assert!(phases[1..].iter().all(|phase| !phase.is_warmup));
                        assert!(phases.iter().all(|phase| {
                            phase.graph_mode == IssuerPhase::default().graph_mode
                        }));
                        assert_eq!(worker_group_count, groups);
                    }
                    other => panic!(
                        "{dispatch:?}/{groups}: agentic_replay must route as agentic nodes, got {other:?}"
                    ),
                }
            }
        }
    }

    /// Without the controller's own agentic lowering, a centralized
    /// legacy agentic run fails closed with the agentic message — even when a
    /// graph corpus that would admit a `weka_trace` graph run is supplied — and
    /// never with a corpus message or the non-centralized wording.
    #[test]
    fn a_centralized_legacy_weka_agentic_run_without_its_lowering_never_falls_to_graph_credits() {
        let corpus = graph_corpus(5);
        for dispatch in [None, Some("centralized")] {
            for groups in [1, 3] {
                for supplied in [None, Some(&corpus)] {
                    let run = weka_run(dispatch, groups);
                    let message = format!(
                        "{:#}",
                        plan_controller_owned_routing(&run, facts_at(groups, supplied))
                            .expect_err("legacy agentic_replay must not take graph credits")
                    );
                    assert!(
                        message
                            .contains("agentic_replay needs the controller's own agentic lowering"),
                        "{dispatch:?}/{groups}/{}: {message}",
                        supplied.is_some()
                    );
                    assert!(
                        !message.contains("corpus facts")
                            && !message.contains("scheduled corpus")
                            && !message.contains("requires centralized dispatch"),
                        "{message}"
                    );
                }
            }
        }
    }

    /// The legacy agentic branch plans from its lowering and never reads an
    /// authored series, so the series rule runs ahead of it: a malformed series
    /// on a rate-controlled phase and a point-valid series on a phase that is
    /// not rate-controlled are both refused at admission, although the same run
    /// without a series is admitted as agentic nodes.
    #[test]
    fn a_centralized_legacy_weka_agentic_run_refuses_malformed_and_unsupported_rate_series() {
        use aiperf_core::config::model::rate_series::{RateSeries, RateSeriesPoint};

        let series = |final_qps: f64| RateSeries {
            points: vec![
                RateSeriesPoint {
                    time_s: 0.0,
                    qps: 2.0,
                },
                RateSeriesPoint {
                    time_s: 5.0,
                    qps: final_qps,
                },
            ],
        };
        let corpus = agentic_corpus(2);
        assert!(
            matches!(
                plan_controller_owned_routing(
                    &weka_run(Some("centralized"), 3),
                    facts_at(3, Some(&corpus))
                ),
                Ok(ControllerRoutingPlan::ControllerOwnedAgentic { .. })
            ),
            "the legacy run without a series must still route as agentic nodes"
        );
        for (phase, authored, expected) in [
            // Malformed: the constant profiling phase with a zero-qps point.
            (1, series(0.0), "point 1: qps must be greater than 0"),
            // Unsupported: a point-valid series on the concurrency warmup.
            (
                0,
                series(4.0),
                "phase 0 rate_series requires a rate-controlled phase type",
            ),
        ] {
            let mut run = weka_run(Some("centralized"), 3);
            run.cfg.phases.as_mut().expect("legacy phases")[phase]
                .common
                .rate_series = Some(authored);
            let message = format!(
                "{:#}",
                plan_controller_owned_routing(&run, facts_at(3, Some(&corpus)))
                    .expect_err("the legacy branch must not skip the series rule")
            );
            assert!(
                message.contains("controller-owned routing rejected phase"),
                "{message}"
            );
            assert!(message.contains(expected), "{message}");
        }
    }

    /// Only the transport and endpoint whose request bodies are
    /// proven byte-identical on controller and worker are admitted; anything
    /// else is refused before any worker group launches, not node by node.
    #[test]
    fn agentic_routing_refuses_unproven_transports_and_endpoints_at_admission() {
        let corpus = agentic_corpus(2);
        let mut grpc = weka_run(Some("centralized"), 2);
        grpc.cfg.transport = Some(aiperf_core::config::model::transport::Transport::Grpc);
        let mut completions = weka_run(Some("centralized"), 2);
        completions.cfg.endpoint = Some(
            aiperf_core::config::model::endpoint::Endpoint::materialized(
                "completions",
                vec!["http://localhost:8000".to_owned()],
            ),
        );
        for run in [grpc, completions] {
            let message = format!(
                "{:#}",
                plan_controller_owned_routing(&run, facts_at(2, Some(&corpus))).unwrap_err()
            );
            assert!(
                message.contains("HTTP transport with the `chat` endpoint only"),
                "{message}"
            );
        }
        let mut chat = weka_run(Some("centralized"), 2);
        chat.cfg.transport = Some(aiperf_core::config::model::transport::Transport::Http);
        chat.cfg.endpoint = Some(
            aiperf_core::config::model::endpoint::Endpoint::materialized(
                "chat",
                vec!["http://localhost:8000".to_owned()],
            ),
        );
        plan_controller_owned_routing(&chat, facts_at(2, Some(&corpus)))
            .expect("http chat is admitted");
    }

    /// The agentic lowering is refused when it lowered nothing to drive.
    #[test]
    fn an_agentic_lowering_with_no_phases_is_refused() {
        let corpus = agentic_corpus(0);
        let run = weka_run(Some("centralized"), 2);
        let message = format!(
            "{:#}",
            plan_controller_owned_routing(&run, facts_at(2, Some(&corpus))).unwrap_err()
        );
        assert!(message.contains("lowered no phases"), "{message}");
    }

    /// A graph run whose corpus genuinely did not resolve still fails closed,
    /// with a graph-specific message distinct from the scheduled one; an empty
    /// resolved graph corpus is named as empty, not as unresolved.
    #[test]
    fn a_graph_run_without_corpus_facts_refuses_with_the_graph_message() {
        for groups in [1, 3] {
            let mut run = weka_run(Some("centralized"), groups);
            run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
            let message = format!(
                "{:#}",
                plan_controller_owned_routing(&run, facts_at(groups, None))
                    .expect_err("an unresolved graph corpus must refuse")
            );
            assert!(
                message.contains("graph corpus facts") && message.contains("did not resolve"),
                "{message}"
            );
            assert!(!message.contains("scheduled corpus"), "{message}");

            let empty = graph_corpus(0);
            let message = format!(
                "{:#}",
                plan_controller_owned_routing(&run, facts_at(groups, Some(&empty)))
                    .expect_err("an empty graph corpus must refuse")
            );
            assert!(message.contains("empty graph corpus"), "{message}");
        }
    }

    /// A scheduled run's unresolved-corpus refusal is unchanged and does not
    /// borrow the graph or legacy-agentic wording.
    #[test]
    fn a_scheduled_run_without_corpus_facts_keeps_the_scheduled_message() {
        let mut run = run_with(Some("centralized"), Some(8), two_phases());
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let message = format!(
            "{:#}",
            plan_controller_owned_routing(&run, facts_at(2, None))
                .expect_err("an unresolved scheduled corpus must refuse")
        );
        assert!(
            message.contains(
                "controller-owned routing (`dispatch: centralized`) needs the scheduled corpus \
                 capacity, which this run did not resolve"
            ),
            "{message}"
        );
        assert!(
            !message.contains("graph") && !message.contains("agentic_replay"),
            "{message}"
        );
        // Autonomous dispatch of a scheduled run still never consults the corpus.
        let mut autonomous = run_with(Some("independent"), Some(8), two_phases());
        autonomous.cfg.datasets = Some(vec![scheduled_dataset()]);
        assert!(matches!(
            plan_controller_owned_routing(&autonomous, facts_at(2, None)),
            Ok(ControllerRoutingPlan::Autonomous)
        ));
    }

    /// A `sessions` budget makes `distributed_run_is_multi_turn` true for a
    /// graph run, and the multi-turn reproduction contract (authored seed,
    /// `sequential` sampler, a per-draw turn vector) would refuse it for
    /// properties that decide nothing about whole traces. Assert it is not
    /// applied: this run samples `shuffle`, has no turn vector, and is still
    /// admitted.
    #[test]
    fn a_graph_run_is_not_held_to_the_multi_turn_reproduction_contract() {
        let mut run = run_with(Some("centralized"), Some(8), graph_phases());
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        run.random_seed = None;
        let graph = graph_corpus(3);
        let multi_turn = RoutingAdmissionFacts {
            worker_group_count: 2,
            corpus: Some(&graph),
            is_multi_turn: true,
        };
        let plan = plan_controller_owned_routing(&run, multi_turn)
            .expect("a shuffled, seedless, session-bounded graph run is still whole-trace");
        assert!(matches!(
            plan,
            ControllerRoutingPlan::ControllerOwned {
                turns_by_conversation: None,
                ..
            }
        ));
        // The same facts on a SCHEDULED run draw from the controller's replay
        // of the seeded sampler instead of corpus order.
        let scheduled = run_with(Some("centralized"), Some(8), two_phases());
        let shuffled = DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampling_strategy: "shuffle".to_owned(),
            ..corpus(6)
        };
        let plan = plan_controller_owned_routing(
            &scheduled,
            RoutingAdmissionFacts {
                corpus: Some(&shuffled),
                ..multi_turn
            },
        )
        .expect("a scheduled shuffled multi-turn run is admitted");
        assert!(matches!(
            plan,
            ControllerRoutingPlan::ControllerOwned {
                draw: CorpusDrawPlan::Sampled { .. },
                ..
            }
        ));
    }

    /// Graph concurrency is assessed from per-worker windows over whole sessions.
    #[test]
    fn an_adaptive_graph_concurrency_phase_is_admitted() {
        let phase = adaptive_phase(
            "concurrency",
            // Graph phases carry `sessions`, never `requests`.
            json!({ "requests": null, "sessions": 40 }),
            json!({}),
        );
        let mut run = run_with(Some("centralized"), Some(8), json!([phase]));
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(4)))
            .expect("graph concurrency uses worker windows and controller session admission");
        assert!(matches!(
            plan,
            ControllerRoutingPlan::ControllerOwned { .. }
        ));
    }

    #[test]
    fn an_adaptive_graph_rate_phase_is_admitted() {
        let phase = adaptive_phase(
            "request_rate",
            json!({ "type": "constant", "rate": 8.0, "requests": null, "sessions": 40 }),
            json!({}),
        );
        let mut run = run_with(Some("centralized"), Some(8), json!([phase]));
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        plan_controller_owned_routing(&run, facts(&graph_corpus(4)))
            .expect("the controller owns the graph adaptive renewal frontier");
    }

    #[test]
    fn graph_prefill_adaptive_accepts_local_minimum_without_an_authored_prefill_cap() {
        let phase = adaptive_phase(
            "prefill_concurrency",
            json!({ "requests": null, "sessions": 40 }),
            json!({ "maximum": 4 }),
        );
        let mut run = run_with(Some("centralized"), Some(8), json!([phase]));
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(4))).unwrap();
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
            panic!("expected controller");
        };
        assert_eq!(phases[0].prefill_concurrency, Some(1));
        assert_eq!(
            phases[0].adaptive.as_ref().unwrap().control_variable,
            AdaptiveControlVariable::PrefillConcurrency
        );
    }

    /// A graph warmup directive is admitted without credits — the worker group
    /// runs its own Clock-bounded recycle loop — but that does not make its
    /// authored `adaptive_scale` admissible. `issuer_adaptive` refuses
    /// `adaptive_scale` on a warmup phase, and the worker group's own
    /// `graph_adaptive_config` refuses it too when it validates the phase it was
    /// handed, so admitting it here would launch a run that every worker group
    /// then rejects. The directive shape must not be an exemption: it is the
    /// same authored field, on the same warmup role, and it is refused at
    /// admission naming it.
    #[test]
    fn an_adaptive_scale_on_a_graph_warmup_directive_is_refused() {
        for (label, prime) in [
            (
                "warmup_requests_per_lane",
                json!({ "warmup_requests_per_lane": 1 }),
            ),
            (
                "agentic_cache_warmup_duration",
                json!({ "agentic_cache_warmup_duration": 12.5 }),
            ),
        ] {
            let mut phase = adaptive_phase(
                "concurrency",
                json!({
                    "name": "warmup",
                    "kind": "warmup",
                    "exclude_from_results": true,
                    "requests": null,
                    "sessions": null,
                    "concurrency": 4,
                }),
                json!({}),
            );
            for (key, value) in prime.as_object().expect("object") {
                phase[key] = value.clone();
            }
            let mut run = run_with(Some("centralized"), Some(8), json!([phase]));
            run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
            let error = plan_controller_owned_routing(&run, facts(&graph_corpus(4))).expect_err(
                &format!("{label}: adaptive_scale on a graph warmup directive"),
            );
            assert!(
                error.to_string().contains("profiling phases"),
                "{label}: {error:#}"
            );
        }
    }

    #[test]
    fn custom_named_warmup_role_selects_graph_directive_authority() {
        let mut run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "concurrency", "name": "cache-prime", "kind": "warmup",
                "exclude_from_results": true, "seamless": false, "concurrency": 4, "warmup_requests_per_lane": 1,
            }]),
        );
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(4))).unwrap();
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
            panic!("expected controller");
        };
        assert_eq!(
            phases[0].graph_mode,
            Some(super::super::super::graph_phase_control::GraphPhaseMode::WarmupDirective)
        );
    }

    /// A cache-pressure or lane-prime warmup takes the worker group's own
    /// Clock-bounded recycle loop instead of the credit-driven workload, so a
    /// controller-issued graph credit would be issued into a lane no one
    /// ever binds. `agentic_cache_warmup_duration` and
    /// `warmup_requests_per_lane` unconditionally route a warmup phase there
    /// even with a positive `sessions` bound. Their directive barrier binds the
    /// control lane without issuing work into an unpolled credit source.
    #[test]
    fn a_graph_pressure_warmup_is_admitted_as_a_directive_without_credits() {
        let cases: &[(&str, serde_json::Value)] = &[
            (
                "agentic_cache_warmup_duration",
                json!([{
                    "type": "concurrency",
                    "name": "warmup",
                    "exclude_from_results": true, "seamless": false,
                    "sessions": 4,
                    "concurrency": 4,
                    "agentic_cache_warmup_duration": 12.5,
                }]),
            ),
            (
                "warmup_requests_per_lane",
                json!([{
                    "type": "concurrency",
                    "name": "warmup",
                    "exclude_from_results": true, "seamless": false,
                    "sessions": 4,
                    "concurrency": 4,
                    "warmup_requests_per_lane": 3,
                }]),
            ),
        ];
        for (label, phases) in cases {
            let mut run = run_with(Some("centralized"), Some(8), phases.clone());
            run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
            let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(4)))
                .unwrap_or_else(|error| panic!("{label}: {error:#}"));
            let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
                panic!("expected controller-owned graph");
            };
            assert_eq!(
                phases[0].graph_mode,
                Some(super::super::super::graph_phase_control::GraphPhaseMode::WarmupDirective)
            );
            assert_eq!(phases[0].requests, None);
            assert_eq!(phases[0].sessions, None);
            assert_eq!(phases[0].duration_ns, None);
        }
    }

    /// An unbound `warmup` phase (no `requests`/`sessions`/`duration` of its
    /// own) is the shape `is_lane_prime_warmup` may also route to the
    /// Clock-bounded recycle loop once its `t*` window is resolved, which
    /// admission cannot see. The directive lets the existing worker-local
    /// warmup selection resolve that window without fabricating a credit budget.
    #[test]
    fn an_unbound_graph_warmup_is_admitted_as_a_directive() {
        let mut run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true, "seamless": false,
                "concurrency": 4,
            }]),
        );
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        let plan = plan_controller_owned_routing(&run, facts(&graph_corpus(4))).unwrap();
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
            panic!("expected graph controller");
        };
        assert_eq!(
            phases[0].graph_mode,
            Some(super::super::super::graph_phase_control::GraphPhaseMode::WarmupDirective)
        );
    }

    /// Graph and scheduled worker groups both execute controller-issued
    /// credits at any local width, including one worker per group.
    #[test]
    fn graph_and_scheduled_runs_are_admitted_at_one_worker_per_group() {
        let mut run = run_with(Some("centralized"), Some(2), graph_phases());
        run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
        plan_controller_owned_routing(&run, facts(&graph_corpus(4)))
            .expect("a graph run needs no per-group worker floor");
        let scheduled = run_with(Some("centralized"), Some(2), two_phases());
        plan_controller_owned_routing(&scheduled, facts(&single_turn_corpus(64)))
            .expect("a scheduled run needs no per-group worker floor");
    }

    /// Controller-owned graph routing is scoped to `centralized`: the
    /// autonomous distributed graph path (`PartitionedGraphTraceSource`) is
    /// untouched by it.
    #[test]
    fn a_graph_run_still_takes_the_autonomous_path() {
        // Unset dispatch resolves to `centralized` (`resolve_dispatch`).
        {
            let dispatch = Some("independent");
            let mut run = run_with(dispatch, Some(8), two_phases());
            run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
            assert_eq!(
                plan_controller_owned_routing(&run, facts(&single_turn_corpus(64)))
                    .expect("autonomous graph admission"),
                ControllerRoutingPlan::Autonomous,
                "dispatch {dispatch:?} on a graph run must stay autonomous"
            );
        }
    }

    #[test]
    fn independent_dispatch_stays_autonomous() {
        // Unset dispatch resolves to `centralized` (`resolve_dispatch`).
        {
            let dispatch = Some("independent");
            let run = run_with(dispatch, Some(8), two_phases());
            assert_eq!(
                plan_controller_owned_routing(&run, facts(&corpus(64))).expect("admission"),
                ControllerRoutingPlan::Autonomous,
                "dispatch {dispatch:?} must not activate controller-owned routing"
            );
        }
    }

    #[test]
    fn issuer_phases_carry_the_authored_budgets_and_arrival_shapes() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        let ControllerRoutingPlan::ControllerOwned {
            phases,
            conversations,
            turns_by_conversation,
            ..
        } = plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission")
        else {
            panic!("a centralized run must activate controller-owned routing");
        };
        assert_eq!(conversations, 64);
        assert_eq!(
            turns_by_conversation, None,
            "a single-turn run keeps the uniform cursor and allocates no vector"
        );
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].requests, Some(8));
        assert_eq!(phases[0].concurrency, Some(4));
        assert_eq!(phases[0].rate_per_sec, None);
        assert_eq!(
            phases[0].arrival.pattern,
            ArrivalPattern::ConcurrencyBurst,
            "a concurrency phase has no arrival process to reproduce"
        );
        assert_eq!(phases[1].requests, Some(40));
        assert_eq!(phases[1].concurrency, Some(16));
        assert_eq!(phases[1].rate_per_sec, Some(12.5));
        assert_eq!(phases[1].arrival.pattern, ArrivalPattern::Constant);
        assert_eq!(
            phases[0].arrival.rng_root, phases[1].arrival.rng_root,
            "every phase restarts the oracle's per-distribution arrival stream, \
             exactly as the local path does"
        );
        assert_eq!(
            phases[1].arrival.rng_root,
            run_rng_root(run.random_seed),
            "the root is the local scheduled path's own, not an ad-hoc one"
        );
    }

    #[test]
    fn ordinary_centralized_seamless_is_refused_before_launch() {
        for dispatch in [None, Some("centralized")] {
            let mut authored = two_phases();
            authored[0]["name"] = json!("first-profile");
            authored[0]["exclude_from_results"] = json!(false);
            authored[1]["seamless"] = json!(true);
            let run = run_with(dispatch, Some(8), authored.clone());
            let error = plan_controller_owned_routing(&run, facts(&single_turn_corpus(64)))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("seamless distributed centralized"),
                "{error}"
            );
            assert!(
                error.contains("issuance-complete/return-drained overlap is unavailable"),
                "{error}"
            );
            authored[1]["seamless"] = json!(false);
            let run = run_with(dispatch, Some(8), authored);
            assert!(matches!(
                plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).unwrap(),
                ControllerRoutingPlan::ControllerOwned { .. }
            ));
        }
    }

    #[test]
    fn seamless_refusal_is_incoming_and_spares_a_semantic_warmup_barrier() {
        let mut authored = two_phases();
        authored[0]["name"] = json!("named-primer");
        authored[0]["kind"] = json!("warmup");
        authored[1]["seamless"] = json!(true);
        let mut last = authored[1].clone();
        last["name"] = json!("last-profile");
        last["seamless"] = json!(false);
        authored.as_array_mut().unwrap().push(last);
        let run = run_with(Some("centralized"), Some(8), authored.clone());
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).unwrap()
        else {
            panic!("controller routing");
        };
        assert!(phases[0].is_warmup && phases[0].seamless_to_next);
        assert!(
            !phases[1].seamless_to_next,
            "the middle phase's incoming flag is not its outbound flag"
        );
        authored[2]["seamless"] = json!(true);
        let run = run_with(Some("centralized"), Some(8), authored);
        let error = plan_controller_owned_routing(&run, facts(&single_turn_corpus(64)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("last-profile"), "{error}");
    }

    #[test]
    fn issuer_lowers_incoming_seamless_and_execution_attribution() {
        let mut authored = two_phases();
        authored[1]["seamless"] = json!(true);
        let run = run_with(Some("centralized"), Some(8), authored);
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).unwrap()
        else {
            panic!("controller routing");
        };
        assert!(phases[0].seamless_to_next);
        assert!(!phases[1].seamless_to_next);
        assert!(phases[0].is_warmup);
        assert!(phases[1].profiling);
    }

    /// The authored jitter must reach the issuer: a `gamma` phase executed as
    /// if it had been authored `constant` at the same mean rate would discard
    /// `smoothness` at admission.
    #[test]
    fn a_jittered_phase_carries_its_pattern_and_smoothness_to_the_issuer() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([
                {
                    "type": "poisson",
                    "name": "warmup",
                    "exclude_from_results": true, "seamless": false,
                    "requests": 8,
                    "rate": 4.0,
                },
                {
                    "type": "gamma",
                    "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "requests": 40,
                    "rate": 12.5,
                    "smoothness": 0.25,
                },
            ]),
        );
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission")
        else {
            panic!("a centralized run must activate controller-owned routing");
        };
        assert_eq!(phases[0].arrival.pattern, ArrivalPattern::Poisson);
        assert_eq!(phases[0].arrival.smoothness, None);
        assert_eq!(phases[1].arrival.pattern, ArrivalPattern::Gamma);
        assert_eq!(
            phases[1].arrival.smoothness,
            Some(0.25),
            "gamma's shape parameter is the whole difference between gamma and poisson"
        );
    }

    #[test]
    fn clustered_phase_parameters_and_rate_series_reach_controller_admission() {
        for (kind, parameters, expected) in [
            (
                "neyman_scott",
                json!({"cluster_size": 3.5, "cluster_span": 0.75}),
                ArrivalPattern::NeymanScott {
                    cluster_size: 3.5,
                    cluster_span: 0.75,
                },
            ),
            (
                "bartlett_lewis",
                json!({"cluster_size": 4.5, "cluster_span": 0.5}),
                ArrivalPattern::BartlettLewis {
                    cluster_size: 4.5,
                    cluster_span: 0.5,
                },
            ),
            (
                "cox",
                json!({"intensity_shape": 0.5, "intensity_interval": 0.125}),
                ArrivalPattern::Cox {
                    intensity_shape: 0.5,
                    intensity_interval: 0.125,
                },
            ),
        ] {
            let mut phase = json!({"type": kind, "name": "profiling", "exclude_from_results": false,
                "seamless": false, "requests": 24, "concurrency": 8, "rate": 12.5,
                "rate_series": {"points": [{"time_s": 0.0, "qps": 12.5}, {"time_s": 1.0, "qps": 25.0}]}});
            phase
                .as_object_mut()
                .unwrap()
                .extend(parameters.as_object().unwrap().clone());
            let run = run_with(Some("centralized"), Some(8), json!([phase]));
            let ControllerRoutingPlan::ControllerOwned { phases, .. } =
                plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).unwrap()
            else {
                panic!("clustered phase must retain centralized routing");
            };
            assert_eq!(phases.len(), 1);
            assert_eq!(phases[0].arrival.pattern, expected);
            assert_eq!(phases[0].arrival.smoothness, None);
            assert_eq!(phases[0].arrival.rng_root, run_rng_root(run.random_seed));
            assert_eq!(phases[0].rate_per_sec, Some(12.5));
            assert_eq!(phases[0].requests, Some(24));
            assert_eq!(phases[0].concurrency, Some(8));
            assert!(phases[0].rate_series.is_some());
        }
    }

    /// A seedless run still has one shared seed — the controller derives it for
    /// every worker group's envelope — so its arrival process is reproducible
    /// per `benchmark_id` rather than being drawn from entropy.
    #[test]
    fn a_seedless_run_still_derives_a_deterministic_run_rng_root() {
        let mut run = run_with(Some("centralized"), Some(8), two_phases());
        run.random_seed = None;
        let plan = || {
            let ControllerRoutingPlan::ControllerOwned { phases, .. } =
                plan_controller_owned_routing(&run, facts(&single_turn_corpus(64)))
                    .expect("admission")
            else {
                panic!("a centralized run must activate controller-owned routing");
            };
            phases
        };
        let first = plan();
        assert_eq!(
            first[1].arrival.rng_root,
            plan()[1].arrival.rng_root,
            "a seedless run's arrival root must be a pure function of the run identity"
        );
        assert_ne!(
            first[1].arrival.rng_root,
            run_rng_root(None),
            "the derivation must use the shared seed the worker envelopes get, not a \
             rootless fallback"
        );
    }

    /// `is_multi_turn` (an authored-config, conservative-whitelist predicate)
    /// is computed independently of the corpus this function resolves. If it
    /// ever under-calls -- a "single-turn" dataset that actually composed a
    /// conversation with more than one turn -- admission must refuse rather
    /// than silently hand the uniform cursor a corpus it will truncate every
    /// such conversation against.
    #[test]
    fn a_multi_turn_corpus_disagreeing_with_a_single_turn_classification_is_refused() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        let error = plan_controller_owned_routing(&run, facts(&corpus(64)))
            .expect_err("a single-turn classification contradicted by the corpus must refuse");
        assert!(
            error.to_string().contains("more than one turn"),
            "error must name the disagreement, not a generic refusal: {error}"
        );
    }

    /// A multi-turn run whose corpus meets the reproduction contract is
    /// admitted, and carries the corpus's *real* per-conversation turn counts
    /// through to the cursor rather than a uniform stand-in.
    #[test]
    fn a_multi_turn_run_carries_the_corpus_turn_counts_into_the_plan() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        let resolved = corpus(6);
        let ControllerRoutingPlan::ControllerOwned {
            conversations,
            turns_by_conversation,
            ..
        } = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect("a reproducible multi-turn corpus is admitted")
        else {
            panic!("a centralized multi-turn run must activate controller-owned routing");
        };
        assert_eq!(conversations, 6);
        assert_eq!(
            turns_by_conversation,
            Some(vec![1, 2, 3, 1, 2, 3]),
            "the plan must carry the corpus's own non-uniform turn counts"
        );
    }

    /// A seedless multi-turn run is admitted: the controller composes its
    /// corpus with the same shared seed `resolve_distributed_seed` derives for
    /// every worker group's envelope, so its turn counts describe the corpus
    /// the worker groups execute.
    #[test]
    fn a_multi_turn_run_without_an_authored_seed_is_admitted() {
        let mut run = run_with(Some("centralized"), Some(8), two_phases());
        run.random_seed = None;
        let resolved = corpus(6);
        let ControllerRoutingPlan::ControllerOwned {
            turns_by_conversation,
            ..
        } = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect("a seedless multi-turn centralized run is admitted")
        else {
            panic!("a seedless centralized multi-turn run must be controller-owned");
        };
        assert_eq!(turns_by_conversation, Some(vec![1, 2, 3, 1, 2, 3]));
    }

    /// A shuffle/random corpus is admitted: the controller replays the run's
    /// seeded sampler from the corpus's sampler root and names each drawn
    /// index, which the worker groups resolve as a plain sampleable position.
    #[test]
    fn a_multi_turn_run_under_a_seeded_sampler_draws_from_the_controller() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        for strategy in ["shuffle", "random"] {
            let resolved = DistributedCorpusFacts {
                cache_bust: None,
                graph: None,
                agent_task_source: None,
                sampling_strategy: strategy.to_owned(),
                ..corpus(6)
            };
            let ControllerRoutingPlan::ControllerOwned {
                draw,
                turns_by_conversation,
                ..
            } = plan_controller_owned_routing(
                &run,
                RoutingAdmissionFacts {
                    is_multi_turn: true,
                    ..facts(&resolved)
                },
            )
            .unwrap_or_else(|error| panic!("{strategy} must be admitted: {error:#}"))
            else {
                panic!("a centralized run must be controller-owned");
            };
            assert_eq!(
                draw,
                CorpusDrawPlan::Sampled {
                    strategy: strategy.to_owned(),
                    root: resolved.sampler_root,
                }
            );
            assert_eq!(turns_by_conversation, Some(vec![1, 2, 3, 1, 2, 3]));
        }
    }

    #[test]
    fn full_pass_refuses_normalized_random_and_custom_sampling() {
        for strategy in [" Random ", "custom"] {
            let mut run = run_with(Some("centralized"), Some(8), two_phases());
            let profiling = &mut run.cfg.phases.as_mut().unwrap()[1];
            profiling.common.requests = None;
            profiling.common.sessions = Some(PhaseSessions::All);
            let resolved = DistributedCorpusFacts {
                sampling_strategy: strategy.to_owned(),
                ..corpus(6)
            };
            let error = plan_controller_owned_routing(
                &run,
                RoutingAdmissionFacts {
                    is_multi_turn: true,
                    ..facts(&resolved)
                },
            )
            .expect_err("unsupported full-pass sampling must fail closed");
            assert!(
                error.to_string().contains("sequential or shuffle"),
                "{error:#}"
            );
        }
    }

    #[test]
    fn graph_full_pass_uses_phase_effective_root_count() {
        let mut run = run_with(Some("centralized"), Some(8), two_phases());
        run.cfg.datasets = Some(
            serde_json::from_value(json!([{
                "type": "file", "format": "dag_jsonl", "path": "/tmp/graph.jsonl",
                "sampling": "sequential", "options": {},
            }]))
            .unwrap(),
        );
        let profiling = &mut run.cfg.phases.as_mut().unwrap()[1];
        profiling.common.requests = None;
        profiling.common.sessions = Some(PhaseSessions::All);
        let resolved = DistributedCorpusFacts {
            graph: Some(
                crate::kernel::distributed_hooks::DistributedGraphCorpusFacts {
                    input_format: "dag_jsonl".into(),
                    root_count: 2,
                    node_count: 6,
                    phase_count: 2,
                    graph_loop: None,
                    full_pass_root_counts: std::collections::BTreeMap::from([(1, 3)]),
                    full_pass_export_session_counts: std::collections::BTreeMap::from([(1, 2)]),
                },
            ),
            ..corpus(2)
        };
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect("the filtered graph full pass is admitted") else {
            panic!("a centralized graph run must be controller-owned");
        };
        assert_eq!(phases[1].sessions, Some(3));
    }

    /// The controller answers `None` for turn counts when a phase narrows the
    /// resident view (an authored fixed schedule). That must refuse, not fall
    /// back to a uniform guess.
    #[test]
    fn a_multi_turn_run_with_underivable_turn_counts_is_refused() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        let resolved = DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            turns_by_draw_position: None,
            ..corpus(6)
        };
        let error = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect_err("underivable turn counts must be refused");
        assert!(error.to_string().contains("turn counts"), "{error:#}");
    }

    /// A vector that does not cover the corpus would leave the cursor naming
    /// positions it has no length for, which is exactly the uniform assumption
    /// the cursor must not make. Fail closed instead.
    #[test]
    fn a_multi_turn_turn_count_vector_that_misses_the_corpus_is_refused() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        let resolved = DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampleable_capacity: 9,
            ..corpus(6)
        };
        let error = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect_err("a short turn-count vector must be refused");
        assert!(error.to_string().contains("no length for"), "{error:#}");
    }

    /// A multi-turn run outside the *phase* boundary must still be refused by
    /// its phase shape, not by a turn-count derivation it never needed —
    /// otherwise the operator is told to fix the wrong thing. The offending
    /// shape here is a rate actuator on a phase with no rate for it to
    /// retarget, which the phase loop rejects before any turn-count work.
    #[test]
    fn a_multi_turn_unsatisfiable_actuator_is_refused_by_its_phase_shape() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "requests": 10,
                "concurrency": 4,
                "rate_ramp": { "duration": 5.0, "strategy": "linear" },
            }]),
        );
        let resolved = DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            sampling_strategy: "shuffle".to_owned(),
            ..corpus(6)
        };
        let error = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect_err("a rate actuator on a rateless phase must be refused");
        assert!(
            error.to_string().contains("no authored request rate"),
            "{error:#}"
        );
    }

    /// A `sessions` bound is a real, modeled shape now: the issuer stops
    /// *starting* sessions at the bound while already-started ones run to their
    /// authored turn count. Such a run is multi-turn by classification, so it
    /// still has to satisfy the multi-turn reproduction contract.
    #[test]
    fn a_session_bounded_multi_turn_phase_is_admitted_with_its_bound() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "sessions": 4,
                "concurrency": 2,
            }]),
        );
        let resolved = corpus(6);
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                is_multi_turn: true,
                ..facts(&resolved)
            },
        )
        .expect("a reproducible session-bounded multi-turn run is admitted") else {
            panic!("a centralized run must activate controller-owned routing");
        };
        assert_eq!(phases[0].sessions, Some(4));
        assert_eq!(
            phases[0].requests, None,
            "a session-bounded phase carries no request budget to also stop on"
        );
    }

    /// A `duration` bound needs nothing from the worker groups: their phase plan
    /// already drops every stop bound, so the controller's own deadline is the
    /// only thing that ends the phase.
    #[test]
    fn a_duration_bounded_phase_is_admitted_with_its_deadline() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "duration": 2.5,
                "rate": 4.0,
            }]),
        );
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission")
        else {
            panic!("a centralized run must activate controller-owned routing");
        };
        assert_eq!(phases[0].duration_ns, Some(2_500_000_000));
        assert_eq!(phases[0].requests, None);
    }

    /// The prefill pool is modeled at the controller now: `FirstToken` already
    /// crosses the credit lane naming the credit it belongs to, which is
    /// exactly the release signal the local path's prefill guard uses.
    #[test]
    fn a_prefill_bounded_phase_is_admitted_with_its_pool() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "requests": 10,
                "rate": 4.0,
                "concurrency": 8,
                "prefill_concurrency": 3,
            }]),
        );
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission")
        else {
            panic!("a centralized run must activate controller-owned routing");
        };
        assert_eq!(phases[0].prefill_concurrency, Some(3));
        assert_eq!(phases[0].concurrency, Some(8));
    }

    #[test]
    fn a_worker_group_with_one_execution_worker_is_admitted() {
        // Four workers across four worker groups is one each: a lone worker
        // hosts its group's controller-issued credits on the issuer's reactor.
        let run = run_with(Some("centralized"), Some(4), two_phases());
        let resolved = single_turn_corpus(64);
        let plan = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                worker_group_count: 4,
                ..facts(&resolved)
            },
        )
        .expect("one execution worker per group is admitted");
        assert!(matches!(
            plan,
            ControllerRoutingPlan::ControllerOwned { .. }
        ));
    }

    /// The peer plan's resolved width comes from the member's OWN typed
    /// partition: eight workers across three groups resolve to 3, 3, 2.
    /// A plan derived from the controller's unpartitioned run would resolve the
    /// global 8, which no member ever declares.
    #[test]
    fn a_member_peer_plan_resolves_the_members_own_partitioned_width() {
        let mut run = run_with(Some("centralized"), Some(8), two_phases());
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission");
        let global = CreditPeerPlan::for_partition(&run, None, 1).expect("unpartitioned plan");
        assert_eq!(
            global.slot_policy,
            super::super::protocol::flow::SlotPolicy::FixedResolved(
                std::num::NonZeroU32::new(8).unwrap()
            ),
            "the unpartitioned run resolves the GLOBAL width (the defect's value)"
        );
        for worker_group_id in 0..3 {
            let member = member_run(&run, worker_group_id, 3);
            let plan = routing
                .member_peer_plan(&member)
                .expect("member plan derives")
                .expect("a controller-owned run binds a plan per member");
            assert_eq!(
                plan.slot_policy,
                super::super::protocol::flow::SlotPolicy::FixedResolved(
                    std::num::NonZeroU32::new([3, 3, 2][worker_group_id as usize]).unwrap()
                ),
                "8 workers across 3 groups tile to 3, 3, 2"
            );
            assert_eq!(
                plan.retention,
                vec![
                    super::super::protocol::flow::AuthoredRetention::Finite(8),
                    super::super::protocol::flow::AuthoredRetention::Finite(40),
                ],
                "retention is bound from the same normalized issuer phases"
            );
        }
    }

    /// `workers_min` floors the run total BEFORE tiling, so it never inflates a
    /// member past its tiled share: 8 workers across 3 groups with
    /// `workers_min: 4` still tiles to 3, 3, 2 (member zero is 3, not floored
    /// to 4). A per-member floor would yield 4, 4, 4 = 12.
    #[test]
    fn a_member_peer_plan_floors_at_workers_min_on_the_members_own_width() {
        let mut run = run_with_runtime(Some(8), Some(4), 3, two_phases());
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission");
        // Each member's typed partition carries its tiled share of the FLOORED
        // total (max(8, 4) = 8 -> 3, 3, 2), so member zero resolves 3.
        for (worker_group_id, expected) in [(0u32, 3u32), (1, 3), (2, 2)] {
            let member = member_run(&run, worker_group_id, 3);
            let plan = routing
                .member_peer_plan(&member)
                .expect("member plan derives")
                .expect("a controller-owned run binds a plan per member");
            assert_eq!(
                plan.slot_policy,
                super::super::protocol::flow::SlotPolicy::FixedResolved(
                    std::num::NonZeroU32::new(expected).unwrap()
                ),
                "member {worker_group_id} tiles the floored total to {expected}, not a per-member floor"
            );
        }
    }

    /// The runtime clamp applies the member's own profiling cap to the member's
    /// partitioned width: 8 across 2 groups is 4 per member, which a cap of 6
    /// leaves alone (the unpartitioned run would clamp 8 to 6 — a different,
    /// wrong value), while a cap of 3 clamps the member to 3.
    #[test]
    fn a_member_peer_plan_clamps_to_the_members_own_profiling_concurrency() {
        let phase = |concurrency: u32| {
            json!([{
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "requests": 40,
                "concurrency": concurrency,
            }])
        };
        let mut run = run_with(Some("centralized"), Some(8), phase(6));
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission");
        let plan = routing
            .member_peer_plan(&member_run(&run, 0, 2))
            .expect("member plan derives")
            .expect("a controller-owned run binds a plan per member");
        assert_eq!(
            plan.slot_policy,
            super::super::protocol::flow::SlotPolicy::FixedResolved(
                std::num::NonZeroU32::new(4).unwrap()
            ),
            "min(8/2, 6) = 4 on the member; the unpartitioned min(8, 6) = 6 was the defect"
        );

        let mut run = run_with(Some("centralized"), Some(8), phase(3));
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission");
        let plan = routing
            .member_peer_plan(&member_run(&run, 0, 2))
            .expect("member plan derives")
            .expect("a controller-owned run binds a plan per member");
        assert_eq!(
            plan.slot_policy,
            super::super::protocol::flow::SlotPolicy::FixedResolved(
                std::num::NonZeroU32::new(3).unwrap()
            ),
            "min(8/2, 3) = 3: the member's own cap clamps its partitioned width"
        );
    }

    /// An unset authored width stays peer-declared on the member: the
    /// controller never resolves AUTO from its own CPU budget, and the member's
    /// declared width binds at its `Connected`.
    #[test]
    fn an_auto_members_plan_stays_peer_declared() {
        let mut run = run_with_runtime(None, None, 3, two_phases());
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64))).expect("admission");
        let member = member_run(&run, 0, 3);
        assert_eq!(
            member
                .cfg
                .runtime
                .as_ref()
                .and_then(|runtime| runtime.workers),
            None,
            "an AUTO run's member partition keeps the width unset"
        );
        let plan = routing
            .member_peer_plan(&member)
            .expect("member plan derives")
            .expect("a controller-owned run binds a plan per member");
        assert!(matches!(
            plan.slot_policy,
            super::super::protocol::flow::SlotPolicy::AutoPeerDeclared { .. }
        ));
    }

    /// The static-accuracy grading pool caps a member's width at its per-group
    /// problem share, using the REAL topology count: a member's own typed
    /// partition is normalized to one group, so the plan must carry the run's
    /// actual group count. 16 workers across 2 groups with 7 problems resolve
    /// the member to min(8, max(7/2, 1)) = 3, not the resolved 8.
    #[test]
    fn a_static_accuracy_members_plan_caps_at_the_per_group_problem_share() {
        let mut run = run_with_runtime(Some(16), None, 2, two_phases());
        run.cfg.accuracy = Some(aiperf_core::config::model::config::Accuracy {
            benchmark: "mmlu".to_owned(),
            enable_cot: None,
            grader: None,
            grader_engine: None,
            n_shots: None,
            system_prompt: None,
            tasks: None,
            verbose: false,
        });
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(7))).expect("admission");
        let member = member_run(&run, 0, 2);
        let plan = routing
            .member_peer_plan(&member)
            .expect("member plan derives")
            .expect("a controller-owned run binds a plan per member");
        assert_eq!(
            plan.slot_policy,
            super::super::protocol::flow::SlotPolicy::FixedResolved(
                std::num::NonZeroU32::new(3).unwrap()
            ),
            "min(16/2, max(7/2, 1)) = 3 on the member"
        );
    }

    /// The AUTO floor reduces to the per-group problem share too: workers_min 4
    /// with 5 problems across 2 groups caps the member at 2, below the floor.
    #[test]
    fn an_auto_accuracy_members_floor_reduces_to_the_problem_share() {
        let mut run = run_with_runtime(None, Some(4), 2, two_phases());
        run.cfg.accuracy = Some(aiperf_core::config::model::config::Accuracy {
            benchmark: "mmlu".to_owned(),
            enable_cot: None,
            grader: None,
            grader_engine: None,
            n_shots: None,
            system_prompt: None,
            tasks: None,
            verbose: false,
        });
        run.cfg.datasets = Some(vec![scheduled_dataset()]);
        let routing =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(5))).expect("admission");
        let member = member_run(&run, 0, 2);
        let plan = routing
            .member_peer_plan(&member)
            .expect("member plan derives")
            .expect("a controller-owned run binds a plan per member");
        assert_eq!(
            plan.slot_policy,
            super::super::protocol::flow::SlotPolicy::AutoPeerDeclared {
                min: std::num::NonZeroU32::new(2).unwrap(),
                max: std::num::NonZeroU32::new(2).unwrap(),
            },
            "AUTO floor reduces to the 5-problems/2-groups share of 2"
        );
    }

    #[test]
    fn an_unbounded_phase_is_refused() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "rate": 4.0,
            }]),
        );
        let error = plan_controller_owned_routing(&run, facts(&corpus(64)))
            .expect_err("an unbounded phase must be refused");
        assert!(
            error
                .to_string()
                .contains("`requests`, `sessions`, or `duration`"),
            "{error:#}"
        );
    }

    #[test]
    fn a_fixed_schedule_phase_replays_its_resolved_schedule() {
        use crate::kernel::distributed_hooks::{
            FixedScheduleConversationFacts, FixedSchedulePhaseFacts, FixedScheduleTurnTiming,
        };
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "fixed_schedule",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false, "auto_offset": true,
            }]),
        );
        let schedule = FixedSchedulePhaseFacts {
            phase_index: 0,
            conversations: vec![FixedScheduleConversationFacts {
                conversation_id: "a".to_owned(),
                first_offset_ns: 0,
                continuations: vec![FixedScheduleTurnTiming::AfterDelay(5)],
            }],
            requests: 2,
            sessions: 1,
        };
        let resolved = DistributedCorpusFacts {
            cache_bust: None,
            graph: None,
            agent_task_source: None,
            fixed_schedules: vec![schedule.clone()],
            ..single_turn_corpus(4)
        };
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&resolved))
                .expect("a fixed schedule is replayed by the controller")
        else {
            panic!("a centralized run must be controller-owned");
        };
        assert_eq!(phases[0].requests, Some(2), "the whole filtered trace");
        assert_eq!(phases[0].sessions, Some(1));
        assert_eq!(phases[0].rate_per_sec, None);
        assert_eq!(phases[0].concurrency, None);
        assert_eq!(phases[0].fixed_schedule.as_deref(), Some(&schedule));

        for (cap, expected) in [(1, 1), (5, 2)] {
            let mut capped = run.clone();
            capped.cfg.phases.as_mut().unwrap()[0].common.requests = Some(cap);
            let ControllerRoutingPlan::ControllerOwned { phases, .. } =
                plan_controller_owned_routing(&capped, facts(&resolved)).unwrap()
            else {
                panic!("centralized schedule must be controller-owned")
            };
            assert_eq!(phases[0].requests, Some(expected));
        }

        let error = plan_controller_owned_routing(&run, facts(&single_turn_corpus(4)))
            .expect_err("a schedule the corpus did not resolve cannot be replayed");
        assert!(error.to_string().contains("replay schedule"), "{error:#}");
    }

    /// A multi-turn corpus and the facts a user-centric run needs: its virtual
    /// ages come from the corpus's mean session length, so the turn vector is
    /// not optional here the way it is for a single-turn run.
    fn user_centric_facts(corpus: &DistributedCorpusFacts) -> RoutingAdmissionFacts<'_> {
        RoutingAdmissionFacts {
            worker_group_count: 2,
            corpus: Some(corpus),
            is_multi_turn: true,
        }
    }

    fn user_centric_phase(extra: serde_json::Value) -> serde_json::Value {
        let mut phase = json!({
            "type": "user_centric",
            "name": "profiling",
            "exclude_from_results": false, "seamless": false,
            "requests": 10,
            "rate": 4.0,
            "users": 4,
        });
        if let Some(fields) = extra.as_object() {
            for (key, value) in fields {
                phase[key] = value.clone();
            }
        }
        json!([phase])
    }

    /// A `user_centric` phase is admitted, and reaches the issuer as a
    /// population shape rather than as a rate-paced arrival process.
    ///
    /// The `rate_per_sec: None` assertion is the load-bearing one: it is what
    /// selects the issuer's unpaced arm and hands arrival timing to the phase's
    /// own population cursor. A shape that leaked the authored rate into
    /// `rate_per_sec` would build an interval generator and pace the population
    /// against a second, competing schedule.
    #[test]
    fn a_user_centric_phase_is_admitted_as_a_population_shape() {
        let run = run_with(Some("centralized"), Some(8), user_centric_phase(json!({})));
        let corpus = corpus(64);
        let plan = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect("a user_centric phase is admitted");
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
            panic!("controller-owned routing must be selected");
        };
        let phase = &phases[0];
        assert_eq!(
            phase.rate_per_sec, None,
            "a user_centric phase must leave the issuer unpaced; its cursor owns arrival timing"
        );
        let shape = phase
            .user_centric
            .expect("the population shape reaches the issuer");
        assert_eq!(shape.users, 4);
        assert_eq!(shape.request_rate, 4.0);
        // The fixture's turn counts cycle 1, 2, 3 -> mean exactly 2.
        assert_eq!(shape.average_turns, 2);
    }

    /// A user-centric phase's flat `prefill_concurrency` cap is
    /// admitted controller-side and reaches the issuer, which gates every
    /// credit on it and releases on the `FirstToken` report — the same
    /// phase-agnostic enforcement a rate phase gets, matching the local
    /// scheduler's per-turn pool.
    #[test]
    fn a_user_centric_phase_is_admitted_with_its_prefill_pool() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            user_centric_phase(json!({"prefill_concurrency": 3})),
        );
        let corpus = corpus(64);
        let plan = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect("a user_centric phase with a prefill cap is admitted");
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
            panic!("controller-owned routing must be selected");
        };
        assert_eq!(phases[0].prefill_concurrency, Some(3));
        assert!(phases[0].user_centric.is_some());
    }

    #[test]
    fn a_user_centric_prefill_ramp_reaches_the_centralized_issuer() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            user_centric_phase(json!({
                "prefill_concurrency": 3,
                "prefill_ramp": {"duration": 0.2, "strategy": "linear"}
            })),
        );
        let corpus = corpus(64);
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, user_centric_facts(&corpus))
                .expect("targeted user-centric prefill ramp is admitted")
        else {
            panic!("centralized dispatch must retain controller-owned routing");
        };
        // Ramps take the run root directly (`run_with` authors seed 1).
        let expected = RngRoot::new(Some(1));
        assert!(phases[0].user_centric.is_some());
        assert_eq!(phases[0].prefill_concurrency, Some(3));
        assert_eq!(
            phases[0].prefill_ramp,
            Some(IssuerRamp {
                duration_seconds: 0.2,
                curve: RampCurve::Linear,
                rng_root: expected,
            })
        );
    }

    /// A user-centric `concurrency` cap is the phase's session pool: admitted,
    /// carried as the phase's concurrency (the actuator cell the population
    /// cursor's session admission reads), and rampable like the local pool.
    #[test]
    fn a_user_centric_session_concurrency_cap_is_admitted_as_its_session_pool() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            user_centric_phase(json!({
                "concurrency": 4,
                "concurrency_ramp": {"duration": 2.0, "strategy": "linear"},
            })),
        );
        let corpus = corpus(64);
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, user_centric_facts(&corpus))
                .expect("a user_centric session cap is admitted")
        else {
            panic!("controller-owned routing must be selected");
        };
        assert_eq!(phases[0].concurrency, Some(4));
        assert!(phases[0].concurrency_ramp.is_some());
        assert!(phases[0].user_centric.is_some());
    }

    /// The controller simulates the whole seeded population in one process;
    /// an authored `users` past the sanity ceiling is refused before launch
    /// rather than accepted and let the allocation land on the run's single
    /// issuer.
    #[test]
    fn a_user_centric_population_past_the_sanity_ceiling_is_refused() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            user_centric_phase(json!({"users": MAX_USER_CENTRIC_POPULATION + 1})),
        );
        let corpus = corpus(64);
        let error = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect_err("a population past the sanity ceiling must be refused");
        assert!(format!("{error:#}").contains("sanity ceiling"), "{error:#}");
    }

    /// The same ceiling applies to an adaptive `users` controller's authored
    /// maximum, not only the phase's own starting population.
    #[test]
    fn an_adaptive_users_maximum_past_the_sanity_ceiling_is_refused() {
        let phase = user_centric_phase(json!({
            "duration": 30.0,
            "adaptive_scale": {
                "control_variable": "users",
                "minimum": 2,
                "maximum": f64::from(MAX_USER_CENTRIC_POPULATION) + 1.0,
                "assessment_period_seconds": 5.0,
                "sustain_duration_seconds": 5.0,
                "min_completed_requests": 1,
                "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin",
                "base_step": 1,
                "max_step_multiplier": 1,
                "step_percent": 0.0,
                "sla_filters": [],
            },
        }));
        let run = run_with(Some("centralized"), Some(16), phase);
        let corpus = corpus(64);
        let error = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect_err("an adaptive users maximum past the sanity ceiling must be refused");
        assert!(format!("{error:#}").contains("sanity ceiling"), "{error:#}");
    }

    /// A corpus of single-turn conversations cannot seed a user population: the
    /// virtual-history plan needs a session lifetime to spread users across.
    #[test]
    fn a_user_centric_phase_over_a_single_turn_corpus_is_refused() {
        let run = run_with(Some("centralized"), Some(8), user_centric_phase(json!({})));
        let corpus = single_turn_corpus(64);
        let error = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect_err("a single-turn corpus must be refused");
        assert!(
            format!("{error:#}").contains("average turns >= 2"),
            "{error:#}"
        );
    }

    /// Every ramp and rate-series actuator reaches the issuer's phase, with the
    /// actuator roots the local scheduled path would derive for the same
    /// authored phase at the same effective seed. A test that only checked
    /// "admitted" would pass even if the seeds were invented here.
    #[test]
    fn every_authored_actuator_reaches_the_issuer_phase_with_local_path_seeds() {
        let run = run_with(
            Some("centralized"),
            Some(8),
            json!([{
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "requests": 10,
                "rate": 4.0,
                "concurrency": 8,
                "prefill_concurrency": 3,
                "concurrency_ramp": { "duration": 5.0, "strategy": "linear" },
                "prefill_ramp": { "duration": 2.5, "strategy": "poisson" },
                "rate_ramp": { "duration": 5.0, "strategy": "exponential" },
                "rate_series": { "points": [{ "time_s": 0.0, "qps": 1.0 },
                                            { "time_s": 10.0, "qps": 9.0 }] },
            }]),
        );
        let ControllerRoutingPlan::ControllerOwned { phases, .. } =
            plan_controller_owned_routing(&run, facts(&single_turn_corpus(64)))
                .expect("a fully actuated phase is admitted")
        else {
            panic!("centralized dispatch must plan controller-owned routing");
        };
        let phase = &phases[0];

        // `run_with` authors `random_seed: Some(1)`, which is the effective
        // seed; this reconstructs the local scheduled path's derivation from
        // that value alone.
        let expected = RngRoot::new(Some(1));
        assert_eq!(
            phase.concurrency_ramp,
            Some(IssuerRamp {
                duration_seconds: 5.0,
                curve: RampCurve::Linear,
                rng_root: expected,
            })
        );
        assert_eq!(
            phase.prefill_ramp,
            Some(IssuerRamp {
                duration_seconds: 2.5,
                curve: RampCurve::Poisson,
                rng_root: expected,
            })
        );
        assert_eq!(
            phase.rate_ramp,
            Some(IssuerRamp {
                duration_seconds: 5.0,
                curve: RampCurve::Exponential,
                rng_root: expected,
            })
        );
        assert_eq!(
            phase.rate_series,
            Some(RateSeriesSchedule::new([(0.0, 1.0), (10.0, 9.0)]).unwrap())
        );
    }

    #[test]
    fn an_actuator_without_the_handle_it_actuates_is_refused() {
        let ramped = |extra: serde_json::Value| {
            let mut phase = json!({
                "type": "constant",
                "name": "profiling",
                "exclude_from_results": false, "seamless": false,
                "requests": 10,
                "rate": 4.0,
            });
            for (key, value) in extra.as_object().expect("object").clone() {
                phase[key] = value;
            }
            run_with(Some("centralized"), Some(8), json!([phase]))
        };

        let no_cap = ramped(json!({
            "concurrency_ramp": { "duration": 5.0, "strategy": "linear" },
        }));
        let error = plan_controller_owned_routing(&no_cap, facts(&corpus(64)))
            .expect_err("a concurrency ramp with nothing to ramp must be refused");
        assert!(
            error.to_string().contains("no concurrency cap"),
            "{error:#}"
        );

        // A zero cap is present (`is_some()`) but not a real ramp target; must
        // be refused the same as an absent cap, not accepted and then fail
        // later with a worker group already parked on the credit lane.
        let zero_cap = ramped(json!({
            "concurrency": 0,
            "concurrency_ramp": { "duration": 5.0, "strategy": "linear" },
        }));
        let error = plan_controller_owned_routing(&zero_cap, facts(&corpus(64)))
            .expect_err("a zero concurrency cap must be refused, not accepted as a ramp target");
        assert!(
            error.to_string().contains("no concurrency cap"),
            "{error:#}"
        );

        let no_prefill = ramped(json!({
            "prefill_ramp": { "duration": 5.0, "strategy": "linear" },
        }));
        let error = plan_controller_owned_routing(&no_prefill, facts(&corpus(64)))
            .expect_err("a prefill ramp with nothing to ramp must be refused");
        assert!(
            error
                .to_string()
                .contains("no positive prefill_concurrency"),
            "{error:#}"
        );

        let bad_curve = ramped(json!({
            "concurrency": 4,
            "concurrency_ramp": { "duration": 5.0, "strategy": "sigmoid" },
        }));
        let error = plan_controller_owned_routing(&bad_curve, facts(&corpus(64)))
            .expect_err("an unknown ramp curve must be refused");
        assert!(
            error.to_string().contains("is not a ramp curve"),
            "{error:#}"
        );

        let bad_duration = ramped(json!({
            "concurrency": 4,
            "concurrency_ramp": { "duration": 0.0, "strategy": "linear" },
        }));
        let error = plan_controller_owned_routing(&bad_duration, facts(&corpus(64)))
            .expect_err("a zero-duration ramp must be refused");
        assert!(error.to_string().contains("greater than zero"), "{error:#}");
    }

    #[test]
    fn static_accuracy_dispatch_modes_accept_problem_index_corpus() {
        let corpus = single_turn_corpus(7);
        for dispatch in ["centralized", "independent"] {
            let mut run = run_with(Some(dispatch), Some(2), two_phases());
            run.cfg.accuracy = Some(aiperf_core::config::model::config::Accuracy {
                benchmark: "mmlu-pro".to_owned(),
                enable_cot: None,
                grader: None,
                grader_engine: None,
                n_shots: None,
                system_prompt: None,
                tasks: None,
                verbose: false,
            });
            let plan = plan_controller_owned_routing(&run, facts(&corpus)).unwrap();
            assert_eq!(
                matches!(plan, ControllerRoutingPlan::Autonomous),
                dispatch != "centralized",
                "{dispatch} must retain its scheduling authority"
            );
        }
    }

    #[test]
    fn an_unresolved_corpus_capacity_is_refused() {
        let run = run_with(Some("centralized"), Some(8), two_phases());
        let error = plan_controller_owned_routing(
            &run,
            RoutingAdmissionFacts {
                corpus: None,
                ..facts(&corpus(64))
            },
        )
        .expect_err("an unknown corpus size must be refused");
        assert!(error.to_string().contains("corpus capacity"), "{error:#}");
    }

    /// A valid `adaptive_scale.control_variable: concurrency` phase (`duration:
    /// 5.0` already authored, since it lives on the phase itself, not inside
    /// `adaptive_scale`), so each test below only overrides the one field it
    /// means to break -- mirrors the `ramped` closure pattern above for the
    /// same reason (isolate one admission rule per test). `phase_extra`
    /// overrides fields on the phase (e.g. `duration`, `concurrency`,
    /// `concurrency_ramp`); `spec_extra` overrides fields inside
    /// `adaptive_scale` itself (e.g. `minimum`, `step_policy`).
    fn adaptive_phase(
        control_variable: &str,
        phase_extra: serde_json::Value,
        spec_extra: serde_json::Value,
    ) -> serde_json::Value {
        let mut spec = json!({
            "control_variable": control_variable,
            "minimum": 1,
            "maximum": 8,
            "assessment_period_seconds": 1.0,
            "sustain_duration_seconds": 1.0,
            "min_completed_requests": 1,
            "strategy_type": "ramp_until_fail",
            "step_policy": "sla_margin",
            "base_step": 1,
            "max_step_multiplier": 1,
            "step_percent": 0.0,
            "sla_filters": [],
        });
        for (key, value) in spec_extra.as_object().expect("object").clone() {
            spec[key] = value;
        }
        let mut phase = json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false, "seamless": false,
            "requests": 1000,
            "concurrency": 8,
            "duration": 5.0,
            "adaptive_scale": spec,
        });
        for (key, value) in phase_extra.as_object().expect("object").clone() {
            phase[key] = value;
        }
        phase
    }

    fn admit_adaptive(phase: serde_json::Value) -> Result<()> {
        let run = run_with(Some("centralized"), Some(16), json!([phase]));
        plan_controller_owned_routing(&run, facts(&corpus(64))).map(|_| ())
    }

    /// `adaptive_scale` on a `concurrency` phase with a real cap is admitted at
    /// all. Uses `single_turn_corpus`, not the shared `admit_adaptive` helper's
    /// (deliberately non-uniform) `corpus` fixture -- this is the one
    /// admission test that must actually succeed, so it needs a corpus the
    /// multi-turn cross-check does not refuse.
    #[test]
    fn an_adaptive_concurrency_phase_with_a_real_cap_is_admitted() {
        let phase = adaptive_phase("concurrency", json!({}), json!({}));
        let run = run_with(Some("centralized"), Some(16), json!([phase]));
        plan_controller_owned_routing(&run, facts(&single_turn_corpus(64)))
            .expect("a well-formed adaptive concurrency controller must be admitted");
    }

    /// `adaptive_scale: users` IS admitted on a `user_centric` phase, and seeds
    /// the population at the controller's own floor rather than at the authored
    /// `users` — otherwise the run's first assessment windows are spent walking
    /// back down to a minimum the operator already declared.
    #[test]
    fn an_adaptive_users_controller_on_a_user_centric_phase_is_admitted() {
        let phase = user_centric_phase(json!({
            "duration": 30.0,
            "adaptive_scale": {
                "control_variable": "users",
                "minimum": 2,
                "maximum": 16,
                "assessment_period_seconds": 5.0,
                "sustain_duration_seconds": 5.0,
                "min_completed_requests": 1,
                "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin",
                "base_step": 1,
                "max_step_multiplier": 1,
                "step_percent": 0.0,
                "sla_filters": [],
            },
        }));
        let run = run_with(Some("centralized"), Some(16), phase);
        let corpus = corpus(64);
        let plan = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect("an adaptive users controller on a user_centric phase must be admitted");
        let ControllerRoutingPlan::ControllerOwned { phases, .. } = plan else {
            panic!("controller-owned routing must be selected");
        };
        let shape = phases[0]
            .user_centric
            .expect("the population shape reaches the issuer");
        assert_eq!(
            shape.users, 2,
            "the population starts at the adaptive minimum, not the authored users"
        );
        assert!(
            phases[0].adaptive.is_some(),
            "the controller is lowered too"
        );
    }

    /// Every other control variable is refused on a `user_centric` phase: its
    /// concurrency cap is a session pool and its cadence is not an arrival rate.
    #[test]
    fn a_non_users_control_variable_on_a_user_centric_phase_is_refused() {
        let phase = user_centric_phase(json!({
            "duration": 30.0,
            "adaptive_scale": {
                "control_variable": "request_rate",
                "minimum": 1,
                "maximum": 16,
                "assessment_period_seconds": 5.0,
                "sustain_duration_seconds": 5.0,
                "min_completed_requests": 1,
                "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin",
                "base_step": 1,
                "max_step_multiplier": 1,
                "step_percent": 0.0,
                "sla_filters": [],
            },
        }));
        let run = run_with(Some("centralized"), Some(16), phase);
        let corpus = corpus(64);
        let error = plan_controller_owned_routing(&run, user_centric_facts(&corpus))
            .expect_err("adaptive request_rate on a user_centric phase must be refused");
        assert!(
            format!("{error:#}").contains("only controller-owned adaptive control variable"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_scale_on_a_warmup_phase_is_refused() {
        let phase = adaptive_phase(
            "concurrency",
            json!({ "exclude_from_results": true }),
            json!({}),
        );
        let error = admit_adaptive(phase).expect_err("adaptive_scale on warmup must be refused");
        assert!(error.to_string().contains("profiling phases"), "{error:#}");
    }

    #[test]
    fn an_adaptive_scale_with_no_duration_is_refused() {
        let phase = adaptive_phase("concurrency", json!({ "duration": null }), json!({}));
        assert!(
            phase["duration"].is_null(),
            "fixture must omit duration for this test to be meaningful"
        );
        let error =
            admit_adaptive(phase).expect_err("adaptive_scale with no duration must be refused");
        assert!(error.to_string().contains("duration"), "{error:#}");
    }

    #[test]
    fn an_adaptive_scale_maximum_not_above_minimum_is_refused() {
        let error = admit_adaptive(adaptive_phase(
            "concurrency",
            json!({}),
            json!({ "minimum": 4, "maximum": 4 }),
        ))
        .expect_err("maximum == minimum must be refused");
        assert!(
            error
                .to_string()
                .contains("must be greater than its minimum"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_concurrency_controller_with_no_concurrency_cap_is_refused() {
        let phase = adaptive_phase(
            "concurrency",
            json!({ "type": "poisson", "rate": 4.0, "concurrency": null }),
            json!({}),
        );
        let error = admit_adaptive(phase).expect_err(
            "an adaptive concurrency controller with nothing to control must be refused",
        );
        assert!(
            error.to_string().contains("no concurrency cap"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_concurrency_controller_combined_with_a_concurrency_ramp_is_refused() {
        let phase = adaptive_phase(
            "concurrency",
            json!({ "concurrency_ramp": { "duration": 5.0, "strategy": "linear" } }),
            json!({}),
        );
        let error = admit_adaptive(phase)
            .expect_err("adaptive concurrency plus concurrency_ramp must be refused");
        assert!(
            error.to_string().contains("two actuators would fight"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_concurrency_minimum_below_one_is_refused() {
        let error = admit_adaptive(adaptive_phase(
            "concurrency",
            json!({}),
            json!({ "minimum": 0, "maximum": 8 }),
        ))
        .expect_err("an adaptive concurrency minimum below 1 must be refused");
        assert!(
            error.to_string().contains("must be at least 1"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_prefill_concurrency_controller_with_no_prefill_cap_is_refused() {
        let error = admit_adaptive(adaptive_phase("prefill_concurrency", json!({}), json!({})))
            .expect_err("an adaptive prefill_concurrency controller with no cap must be refused");
        assert!(
            error
                .to_string()
                .contains("no positive prefill_concurrency"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_prefill_concurrency_controller_combined_with_a_prefill_ramp_is_refused() {
        let phase = adaptive_phase(
            "prefill_concurrency",
            json!({
                "prefill_concurrency": 8,
                "prefill_ramp": { "duration": 5.0, "strategy": "linear" },
            }),
            json!({ "maximum": 4 }),
        );
        let error = admit_adaptive(phase)
            .expect_err("adaptive prefill_concurrency plus prefill_ramp must be refused");
        assert!(
            error.to_string().contains("two actuators would fight"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_prefill_concurrency_maximum_above_the_session_cap_is_refused() {
        let phase = adaptive_phase(
            "prefill_concurrency",
            json!({ "prefill_concurrency": 50, "concurrency": 8 }),
            json!({ "maximum": 100 }),
        );
        let error = admit_adaptive(phase).expect_err(
            "an adaptive prefill_concurrency maximum above the session cap must be refused",
        );
        assert!(
            error
                .to_string()
                .contains("must be at most its concurrency cap"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_request_rate_controller_with_no_authored_rate_is_refused() {
        let error = admit_adaptive(adaptive_phase("request_rate", json!({}), json!({}))).expect_err(
            "an adaptive request_rate controller on a rateless (concurrency) phase must be refused",
        );
        assert!(
            error.to_string().contains("no authored request rate"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_request_rate_controller_combined_with_a_rate_ramp_is_refused() {
        let phase = adaptive_phase(
            "request_rate",
            json!({
                "type": "constant",
                "rate": 4.0,
                "rate_ramp": { "duration": 5.0, "strategy": "linear" },
            }),
            json!({}),
        );
        let error = admit_adaptive(phase)
            .expect_err("adaptive request_rate plus rate_ramp must be refused");
        assert!(
            error.to_string().contains("two actuators would fight"),
            "{error:#}"
        );
    }

    /// `users` names a population only a `user_centric` phase has, so it is
    /// refused by name on every other shape rather than silently turning
    /// nothing.
    #[test]
    fn an_adaptive_users_control_variable_is_refused_off_a_user_centric_phase() {
        let error = admit_adaptive(adaptive_phase("users", json!({}), json!({})))
            .expect_err("adaptive_scale.control_variable: users must be refused");
        assert!(
            error.to_string().contains("is not a user_centric phase"),
            "{error:#}"
        );
    }

    #[test]
    fn an_adaptive_assessment_period_below_the_floor_is_refused() {
        let error = admit_adaptive(adaptive_phase(
            "concurrency",
            json!({}),
            json!({ "assessment_period_seconds": 0.1 }),
        ))
        .expect_err("an assessment period below the one-second floor must be refused");
        assert!(error.to_string().contains("floor"), "{error:#}");
    }

    #[test]
    fn an_adaptive_scale_with_an_unknown_step_policy_is_refused() {
        let error = admit_adaptive(adaptive_phase(
            "concurrency",
            json!({}),
            json!({ "step_policy": "not_a_policy" }),
        ))
        .expect_err("an unknown step_policy must be refused");
        assert!(
            error.to_string().contains("is not a step policy"),
            "{error:#}"
        );
    }

    /// `fixed_percent_step`'s `step_percent` is bounded at admission, matching
    /// every other adaptive_scale field: `FixedPercentStep::new` catches it only
    /// at phase start, after every worker group had already been launched.
    #[test]
    fn an_adaptive_scale_fixed_percent_step_with_a_non_positive_percent_is_refused() {
        // NaN/infinity are excluded: JSON cannot represent them (they decode
        // to `null`), so `step_percent`'s `is_finite()` guard against those
        // can only be exercised by a caller constructing the typed config
        // directly, not through this admission path's JSON-sourced phases.
        for percent in [0.0, -5.0] {
            let error = admit_adaptive(adaptive_phase(
                "concurrency",
                json!({}),
                json!({ "step_policy": "fixed_percent_step", "step_percent": percent }),
            ))
            .expect_err(&format!("step_percent {percent} must be refused"));
            assert!(
                error.to_string().contains("step_percent"),
                "{percent}: {error:#}"
            );
        }
    }

    /// The graph engine's AgentPerf v2 loop routes through the controller as
    /// the same WARMUP-then-PROFILING pair a single process runs: the
    /// synthetic warmup is bounded by its primed-lane credit count, both phases
    /// carry the loop facts with one slot per lane, and an autonomous dispatch
    /// is refused because no worker group can see every lane.
    #[test]
    fn a_graph_loop_routes_its_lanes_through_the_controller() {
        let loop_facts = crate::kernel::distributed_hooks::DistributedGraphLoopFacts {
            primed_lanes: vec![true, false],
            loop_digest: [4; 32],
        };
        let mut corpus = graph_corpus(2);
        corpus.graph = Some(
            crate::kernel::distributed_hooks::DistributedGraphCorpusFacts {
                input_format: "dag_jsonl".into(),
                root_count: 2,
                node_count: 9,
                phase_count: 2,
                graph_loop: Some(loop_facts.clone()),
                full_pass_root_counts: std::collections::BTreeMap::new(),
                full_pass_export_session_counts: std::collections::BTreeMap::new(),
            },
        );
        let loop_run = |dispatch: Option<&str>, concurrency: u32| {
            let mut run = run_with(
                dispatch,
                Some(8),
                json!([{
                    "type": "concurrency",
                    "name": "profiling",
                    "exclude_from_results": false, "seamless": false,
                    "concurrency": concurrency,
                    "duration": 43200.0,
                }]),
            );
            run.cfg.datasets = Some(vec![graph_dataset("dag_jsonl")]);
            run.cfg.scenario = Some("agentperf-v2".to_owned());
            run.cfg.replay_engine = Some("graph".to_owned());
            run
        };
        match plan_controller_owned_routing(&loop_run(Some("centralized"), 2), facts(&corpus))
            .unwrap()
        {
            ControllerRoutingPlan::ControllerOwned { phases, .. } => {
                assert_eq!(phases.len(), 2, "{phases:#?}");
                let (warmup, profiling) = (&phases[0], &phases[1]);
                assert_eq!(warmup.name, "warmup");
                assert!(warmup.is_warmup && !warmup.profiling);
                assert_eq!(
                    warmup.requests,
                    Some(1),
                    "the issuer dispatches one primer credit per primed lane, not one per request"
                );
                assert_eq!(warmup.duration_ns, None);
                assert_eq!(warmup.sessions, None);
                assert_eq!(warmup.adaptive, None);
                assert_eq!(warmup.graph_loop, Some(loop_facts.clone()));
                assert_eq!(warmup.concurrency, Some(2));
                assert_eq!(profiling.name, "profiling");
                assert!(!profiling.is_warmup && profiling.profiling);
                assert_eq!(profiling.requests, None);
                assert_eq!(profiling.graph_loop, Some(loop_facts.clone()));
                assert_eq!(profiling.concurrency, Some(2));
            }
            _ => panic!("a centralized graph loop is controller-owned"),
        }
        let error =
            plan_controller_owned_routing(&loop_run(Some("independent"), 2), facts(&corpus))
                .unwrap_err();
        assert!(
            format!("{error:#}").contains("controller-owned routing"),
            "{error:#}"
        );
        let error =
            plan_controller_owned_routing(&loop_run(Some("centralized"), 3), facts(&corpus))
                .unwrap_err();
        assert!(
            format!("{error:#}").contains("one slot per loop lane (2 lanes)"),
            "{error:#}"
        );
        // An empty primer population leaves WARMUP unbounded rather than
        // manufacturing the invalid request bound zero.
        corpus.graph.as_mut().unwrap().graph_loop = Some(
            crate::kernel::distributed_hooks::DistributedGraphLoopFacts {
                primed_lanes: vec![false, false],
                loop_digest: [5; 32],
            },
        );
        match plan_controller_owned_routing(&loop_run(Some("centralized"), 2), facts(&corpus))
            .unwrap()
        {
            ControllerRoutingPlan::ControllerOwned { phases, .. } => {
                assert_eq!(phases[0].requests, None);
            }
            _ => panic!("a centralized graph loop is controller-owned"),
        }
        // An ordinary graph run carries no loop.
        corpus.graph.as_mut().unwrap().graph_loop = None;
        let mut ordinary = loop_run(Some("centralized"), 2);
        ordinary.cfg.scenario = None;
        match plan_controller_owned_routing(&ordinary, facts(&corpus)).unwrap() {
            ControllerRoutingPlan::ControllerOwned { phases, .. } => {
                assert_eq!(phases[0].graph_loop, None);
            }
            _ => panic!("a centralized graph run is controller-owned"),
        }
    }
}
