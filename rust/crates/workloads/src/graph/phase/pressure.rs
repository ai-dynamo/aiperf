// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Warmup pressure and trajectory-split planning for a graph phase.
//!
//! Pressure templates, the shared corpus draw, lane and pass-zero resolution,
//! the per-lane `t*` plan rewrites and the prepared recycle description are
//! decision state: they decide which warmup instances to send and when. The
//! clock-driven recycle loop that dispatches them is the engine's live binding.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};

use aiperf_core::dispatch::identity::IdentityScope;
use aiperf_core::model::graph::model::{
    GraphTracePlan, GraphTraceProgram, ParsedGraph, TraceRecord,
};
use aiperf_core::protocol::protocol_dto::{PhaseCommonSpec, PhaseSpec};

use crate::graph::phase::GraphLaneIdentity;
use crate::graph::phase::plan::single_trace_parsed;
use crate::graph::snapshot::{chop_trie_at_tstar, rewrite_for_warmup};
use crate::graph::tstar::TStarWindow;
use crate::graph::tstar::{PermutationDraw, TStarSampler, WindowTStarSampler, trace_duration_us};
use crate::graph::workload::{GraphTraceInstanceSequence, GraphWorkloadError};
use crate::scheduling::time_units::seconds_to_u64_ns;

/// One dispatchable warmup plan and its handoff identity.
#[derive(Clone)]
pub struct PressureTemplate {
    pub plan: GraphTracePlan,
    pub template_id: String,
    /// Zero-based occurrence of `template_id` in the full pre-split corpus.
    pub template_occurrence: u64,
    pub t_star_us: f64,
    pub duration_us: f64,
    /// Full plan used to prime higher lanes at their lane-salted `t*`.
    pub original_plan: GraphTracePlan,
}

/// Prepared warmup lane-driver inputs, carried on the warmup
/// prepared phase until the phase execution binds a placement + progress.
///
/// Present when the warmup phase carries `agentic_cache_warmup_duration` (extended
/// cache-pressure recycle) **or** when it is an unbound AgentX lane-prime barrier
/// under an active `t*` window. `None` leaves the warmup on the single-pass
/// workload path (full-corpus one-pass without a `t*` window).
pub struct PreparedPressureRecycle {
    /// Composition replaces the direct-runtime scope with resolved run custody.
    pub identity_scope: aiperf_core::dispatch::identity::IdentityScope,
    pub templates: Rc<Vec<PressureTemplate>>,
    /// Clock-driven pressure budget in nanoseconds (`cache_pressure_duration`).
    /// Zero for lane-prime (`prime_once`), which stops after the first instance.
    pub duration_ns: i64,
    /// Requested concurrent lane count (the CONCURRENCY_BURST warmup width).
    pub lane_target: usize,
    /// `--num-conversations` lane clamp, if any; lane-prime sets this to concurrency.
    pub session_limit: Option<u64>,
    /// Whether an explicit phase stop condition exists (governs the corpus
    /// lane clamp in [`pressure_resolve_lane_count`]); false for unbound warmups.
    pub recycle_bounded: bool,
    /// Trajectory-start window for each recycle lane's salted `t*`.
    pub t_star: TStarWindow,
    /// AgentX lane-prime: each lane runs exactly one pass-0 instance then stops
    /// (no duration recycle). Extended cache-pressure sets this `false`.
    pub prime_once: bool,
    /// Post-primer request allowance for each live lane.
    pub requests_per_lane: Option<u32>,
    /// Run-scoped source identity shared with the other phases and trace sources.
    /// Pressure-minted instances retain their correlation, routing and cache
    /// identity independently of report-admission numbering.
    pub trace_instances: GraphTraceInstanceSequence,
}

/// True when the authored warmup has no request/session/duration/
/// `agentic_cache_warmup_duration` bound (scenario auto-injected barrier shape).
pub fn is_unbound_warmup(common: &PhaseCommonSpec) -> bool {
    common.is_warmup()
        && common.sessions.is_none()
        && common.requests.is_none()
        && common.duration.is_none()
        && common.agentic_cache_warmup_duration.is_none()
}

/// True when an unbound warmup should run AgentX lane-prime semantics: warm only
/// `concurrency` in-flight lanes at the turn before `t*`, then hand off.
///
/// Requires an active trajectory-start window (`[0,0]` disables `t*` and keeps
/// the full-corpus one-pass workload path).
pub fn is_lane_prime_warmup(common: &PhaseCommonSpec, t_star: TStarWindow) -> bool {
    is_unbound_warmup(common) && (t_star.start_min_ratio != 0.0 || t_star.start_max_ratio != 0.0)
}

/// Strategy-aware corpus draw shared by pressure and profiling recycle.
pub struct PressureDraw {
    /// The shared resolved draw (identical semantics to the profiling recycle's
    /// `CyclingGraphTraceSource` draw), unifying both draw sites.
    inner: PermutationDraw,
}

impl PressureDraw {
    /// Build the draw from a resolved `t*` window: the strategy governs the remap
    /// and the run root (`run_random_seed`) salts the per-strategy child seed.
    pub fn from_window(t_star: TStarWindow) -> Self {
        Self {
            inner: t_star.recycle_draw(),
        }
    }

    /// Remap draw counter `x` to a corpus index in `[0, total)`; delegates to the
    /// resolved [`PermutationDraw`] (`Sequential` is its byte-unchanged
    /// `x % total`).
    pub fn index(&self, x: u64, total: usize) -> usize {
        self.inner.index(x, total)
    }
}

/// Resolve pressure concurrency, respecting session and finite-corpus bounds.
pub fn pressure_resolve_lane_count(
    concurrency: usize,
    total: usize,
    session_limit: Option<u64>,
    recycle_bounded: bool,
) -> usize {
    let mut lanes = concurrency;
    if let Some(sessions) = session_limit
        && sessions > 0
    {
        lanes = lanes.min(usize::try_from(sessions).unwrap_or(usize::MAX));
    }
    if !recycle_bounded {
        lanes = lanes.min(total);
    }
    lanes.max(1)
}

/// Assign each lane the next template spawnable at that lane's sampled `t*`.
///
/// Returns the assigned corpus indices and the next undrawn cursor. Rewritten
/// plans are cached so validation and dispatch use the same graph.
pub fn pressure_resolve_pass0_lanes(
    templates: &[PressureTemplate],
    lanes: usize,
    draw: &PressureDraw,
    t_star: TStarWindow,
    cache: &RefCell<HashMap<(usize, u64), GraphTracePlan>>,
) -> (Vec<usize>, u64) {
    let n = templates.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut pass0 = Vec::new();
    let mut cursor: u64 = 0;
    // Bound the skip walk so an unspawnable corpus cannot spin.
    let max_cursor = lanes as u64 + n as u64;
    while pass0.len() < lanes && cursor < max_cursor {
        let idx = draw.index(cursor, n);
        cursor = cursor.saturating_add(1);
        // Judge spawnability at the candidate's target lane and salted `t*`.
        let rank = u64::try_from(pass0.len()).unwrap_or(u64::MAX);
        let lane_t_star_us = sample_lane_tstar(&templates[idx], rank, t_star);
        let plan = pressure_plan_for_lane(templates, idx, rank, lane_t_star_us, t_star, cache);
        if !plan.graph.nodes.is_empty() {
            pass0.push(idx);
        }
    }
    (pass0, cursor)
}

/// Compute a plan's lane-0 trajectory-start `t*` in microseconds.
pub fn sample_plan_tstar(original_plan: &GraphTracePlan, t_star: TStarWindow) -> f64 {
    if t_star.start_min_ratio == 0.0 && t_star.start_max_ratio == 0.0 {
        return 0.0;
    }
    let sampler = WindowTStarSampler {
        start_min_ratio: t_star.start_min_ratio,
        start_max_ratio: t_star.start_max_ratio,
        random_seed: t_star.random_seed,
    };
    let duration_us = plan_trace_duration_us(original_plan);
    sampler.sample_t_star(&original_plan.trace.id, 0, duration_us)
}

/// Resolve a recycle lane's salted trajectory-start `t*` in microseconds.
pub fn sample_lane_tstar(template: &PressureTemplate, lane: u64, t_star: TStarWindow) -> f64 {
    lane_salted_tstar(
        &template.template_id,
        template.t_star_us,
        template.duration_us,
        lane,
        t_star,
    )
}

/// Draw the shared warmup/profiling lane-salted `t*`.
///
/// Lane zero and the default window reuse `lane_0_tstar_us`; higher lanes derive
/// a salted instant from the template, lane, and replayable duration.
fn lane_salted_tstar(
    template_id: &str,
    lane_0_tstar_us: f64,
    duration_us: f64,
    lane: u64,
    t_star: TStarWindow,
) -> f64 {
    if lane == 0 || (t_star.start_min_ratio == 0.0 && t_star.start_max_ratio == 0.0) {
        return lane_0_tstar_us;
    }
    let sampler = WindowTStarSampler {
        start_min_ratio: t_star.start_min_ratio,
        start_max_ratio: t_star.start_max_ratio,
        random_seed: t_star.random_seed,
    };
    sampler.sample_t_star(template_id, lane, duration_us)
}

/// Resolve a profiling lane's trajectory-start `t*` in microseconds.
pub fn profiling_sample_lane_tstar(
    original_plan: &GraphTracePlan,
    lane: u64,
    t_star: TStarWindow,
) -> f64 {
    lane_salted_tstar(
        &original_plan.trace.id,
        sample_plan_tstar(original_plan, t_star),
        plan_trace_duration_us(original_plan),
        lane,
        t_star,
    )
}

/// Resolve and cache the warmup graph for a recycle lane.
pub fn pressure_plan_for_lane(
    templates: &[PressureTemplate],
    template_index: usize,
    lane: u64,
    lane_t_star_us: f64,
    t_star: TStarWindow,
    cache: &RefCell<HashMap<(usize, u64), GraphTracePlan>>,
) -> GraphTracePlan {
    let template = &templates[template_index];
    // Lane zero and the default window use the prebuilt warmup graph.
    if lane == 0 || (t_star.start_min_ratio == 0.0 && t_star.start_max_ratio == 0.0) {
        return template.plan.clone();
    }
    let key = (template_index, lane);
    if let Some(cached) = cache.borrow().get(&key) {
        return cached.clone();
    }
    // Prime the full graph at this lane's salted `t*`.
    let parsed = single_trace_parsed(&template.original_plan);
    let rewritten = rewrite_for_warmup(&parsed, lane_t_star_us);
    let plan = GraphTracePlan {
        graph: rewritten.graph,
        trace: template.original_plan.trace.clone(),
        arrival_offset_ns: template.original_plan.arrival_offset_ns,
    };
    cache.borrow_mut().insert(key, plan.clone());
    plan
}

/// Chop a template's original plan at the lane's salted `t*`.
///
/// The returned plan is the pristine post-`t*` remainder: the caller stamps the
/// per-instance trace id and warmup token cap on it. A lane consumes its
/// remainder exactly once, so the chop is not cached.
fn post_snapshot_plan(template: &PressureTemplate, lane_t_star_us: f64) -> GraphTracePlan {
    let parsed = single_trace_parsed(&template.original_plan);
    let post_snapshot = chop_trie_at_tstar(&parsed, lane_t_star_us);
    GraphTracePlan {
        graph: post_snapshot.graph,
        trace: template.original_plan.trace.clone(),
        arrival_offset_ns: template.original_plan.arrival_offset_ns,
    }
}

/// Select a quota-mode recycle lane's dispatch plan and replay origin.
///
/// The lane's first post-primer instance replays the post-`t*` remainder of
/// the template it primed; every later recycle draws a fresh full trajectory.
/// The remainder is the same template under a new instance identity (fresh
/// instance id and ordinal, hence a new `x_correlation_id` and, under
/// `FirstTurnPrefix`, a new cache-bust marker), not the primed conversation
/// itself. The oracle instead continues the snapshot states under their
/// existing correlation ids (`_dispatch_accelerated_trajectory`) until that
/// root drains, then draws a fresh root from the dataset sampler and builds its
/// turn 0 (`_spawn_from_recycle_or_id` -> `_dispatch_recycled_on_lane`). This aligns the recycle sourcing (which
/// template, which
/// turns) with the oracle, not request identity. Replaying the remainder on
/// every recycle would re-send its leading turn and leave the lane's frontier
/// a turn later.
///
/// The returned origin is registered on the lane for the warmup handoff. A
/// recycled full-replay instance's origin is the conversation start (`0.0`), so
/// its frontier chop keeps every unexecuted node; the remainder keeps the lane's
/// salted `t*` (`LaneHandoff::t_star_us`).
pub fn quota_recycle_plan(
    template: &PressureTemplate,
    lane_t_star_us: f64,
    used_remainder: bool,
) -> (GraphTracePlan, f64) {
    if used_remainder {
        (template.original_plan.clone(), 0.0)
    } else {
        (post_snapshot_plan(template, lane_t_star_us), lane_t_star_us)
    }
}

/// Resolve and cache the profiling plan for a pass-zero lane.
pub fn profiling_plan_for_lane(
    original_plans: &[GraphTracePlan],
    split: &[GraphTracePlan],
    template_index: usize,
    lane: u64,
    t_star: TStarWindow,
    cache: &RefCell<HashMap<(usize, u64), GraphTracePlan>>,
) -> GraphTracePlan {
    // Lane zero and the default window use the prebuilt profiling split.
    if lane == 0 || (t_star.start_min_ratio == 0.0 && t_star.start_max_ratio == 0.0) {
        return split[template_index].clone();
    }
    let key = (template_index, lane);
    if let Some(cached) = cache.borrow().get(&key) {
        return cached.clone();
    }
    // Chop the full graph at this lane's salted `t*`.
    let original = &original_plans[template_index];
    let lane_t_star_us = profiling_sample_lane_tstar(original, lane, t_star);
    let parsed = single_trace_parsed(original);
    let rewritten = chop_trie_at_tstar(&parsed, lane_t_star_us);
    let plan = GraphTracePlan {
        graph: rewritten.graph,
        trace: original.trace.clone(),
        arrival_offset_ns: original.arrival_offset_ns,
    };
    cache.borrow_mut().insert(key, plan.clone());
    plan
}

/// Measure a root plan's replayable span in microseconds.
pub fn plan_trace_duration_us(plan: &GraphTracePlan) -> f64 {
    let view_trace = TraceRecord {
        id: plan.trace.id.clone(),
        graph_ref: None,
        initial_state: plan.trace.initial_state.clone(),
    };
    let parsed = ParsedGraph {
        graph: plan.graph.clone(),
        graphs: std::collections::BTreeMap::new(),
        traces: vec![view_trace.clone()],
    };
    trace_duration_us(&parsed, &view_trace)
}

/// Admit one pressure instance using its run/phase and logical source coordinates.
pub fn pressure_instance_id(
    scope: &aiperf_core::dispatch::identity::IdentityScope,
    template: &str,
    lane: u64,
    generation: u64,
    ordinal: u64,
) -> Result<String> {
    // A pressure recycle is a new lifetime of this logical lane, not an
    // occurrence assigned by whichever sibling lane completed first.
    let lane = u32::try_from(lane).context("graph pressure logical lane exceeds u32")?;
    let mut coordinate = scope.coordinate(template, generation, 0, 0, 0);
    coordinate.lane = scope
        .lane
        .checked_add(u64::from(lane))
        .ok_or_else(|| anyhow!("graph pressure absolute lane exceeds u64"))?;
    let id = scope.mint.borrow_mut().mint(
        aiperf_core::dispatch::identity::IdentityKind::Session,
        coordinate,
    )?;
    Ok(format!("{template}::{}::instance-{ordinal}", id.simple()))
}

/// Assign each full-corpus plan its zero-based occurrence within its trace id.
///
/// Compute this before empty `t*` snapshots are filtered so a later duplicate
/// retains the same identity through pressure dispatch and profiling resume.
pub fn pressure_template_occurrences(original_plans: &[GraphTracePlan]) -> Vec<u64> {
    let mut next_by_id = HashMap::<&str, u64>::new();
    original_plans
        .iter()
        .map(|plan| {
            let next = next_by_id.entry(plan.trace.id.as_str()).or_default();
            let occurrence = *next;
            *next = next.saturating_add(1);
            occurrence
        })
        .collect()
}

/// Build lane-driver inputs for extended cache-pressure or AgentX lane-prime warmup.
pub fn build_pressure_recycle(
    warmup_plans: &[GraphTracePlan],
    original_plans: &[GraphTracePlan],
    original_occurrences: &[u64],
    phase: &PhaseSpec,
    common: &PhaseCommonSpec,
    t_star: TStarWindow,
    trace_instances: GraphTraceInstanceSequence,
) -> Result<Option<PreparedPressureRecycle>> {
    if !common.is_warmup() {
        return Ok(None);
    }
    ensure!(
        original_occurrences.len() == original_plans.len(),
        "graph pressure occurrence count must match the original corpus"
    );
    let lane_target = phase.concurrency().unwrap_or(1).max(1);
    if let Some(duration_s) = common.agentic_cache_warmup_duration {
        ensure!(
            duration_s.is_finite() && duration_s > 0.0,
            "warmup agentic_cache_warmup_duration must be finite and positive"
        );
        let duration_ns = i64::try_from(seconds_to_u64_ns(duration_s)?)
            .context("warmup cache-pressure duration in nanoseconds exceeds i64")?;
        // `warmup_plans` is `original_plans` split at t* and then filtered. The
        // caller pre-filters originals alongside the surviving snapshots, but
        // pairing by id alone is insufficient: conditional graphs permit
        // duplicate trace ids with different graphs. Consume originals in
        // occurrence order within each id so every warmup keeps its own graph,
        // including when a higher lane rewrites that graph at a nonzero t*.
        let mut originals_by_id = std::collections::HashMap::<
            &str,
            std::collections::VecDeque<(&GraphTracePlan, u64)>,
        >::new();
        for (original_plan, occurrence) in original_plans.iter().zip(original_occurrences) {
            originals_by_id
                .entry(original_plan.trace.id.as_str())
                .or_default()
                .push_back((original_plan, *occurrence));
        }
        let templates = warmup_plans
            .iter()
            .map(|warmup_plan| {
                let (original_plan, template_occurrence) = originals_by_id
                    .get_mut(warmup_plan.trace.id.as_str())
                    .and_then(|occurrences| occurrences.pop_front())
                    .with_context(|| {
                        format!(
                            "warmup plan {:?} has no original plan in the retained corpus",
                            warmup_plan.trace.id
                        )
                    })?;
                Ok(PressureTemplate {
                    plan: warmup_plan.clone(),
                    template_id: warmup_plan.trace.id.clone(),
                    template_occurrence,
                    t_star_us: sample_plan_tstar(original_plan, t_star),
                    duration_us: plan_trace_duration_us(original_plan),
                    original_plan: original_plan.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let template_count =
            u64::try_from(templates.len()).context("graph pressure template count exceeds u64")?;
        // The pressure deadline does not make corpus recycling bounded.
        let recycle_bounded =
            common.duration.is_some() || common.requests.is_some() || common.sessions.is_some();
        return Ok(Some(PreparedPressureRecycle {
            identity_scope: aiperf_core::dispatch::identity::IdentityScope::local_declared(
                "graph-pressure",
            ),
            templates: Rc::new(templates),
            duration_ns,
            lane_target,
            session_limit: common
                .sessions
                .and_then(|sessions| sessions.resolve(Some(template_count))),
            recycle_bounded,
            t_star,
            prime_once: false,
            requests_per_lane: None,
            trace_instances,
        }));
    }
    if !is_lane_prime_warmup(common, t_star) && common.warmup_requests_per_lane.is_none() {
        return Ok(None);
    }
    // AgentX lane-prime: rebuild primes from the full corpus so empty t*
    // snapshots drop without mis-zipping against filtered warmup plans.
    let templates = original_plans
        .iter()
        .zip(original_occurrences)
        .map(|(original_plan, template_occurrence)| {
            let t_star_us = sample_plan_tstar(original_plan, t_star);
            let parsed = single_trace_parsed(original_plan);
            let rewritten = rewrite_for_warmup(&parsed, t_star_us);
            PressureTemplate {
                plan: GraphTracePlan {
                    graph: rewritten.graph,
                    trace: original_plan.trace.clone(),
                    arrival_offset_ns: original_plan.arrival_offset_ns,
                },
                template_id: original_plan.trace.id.clone(),
                template_occurrence: *template_occurrence,
                t_star_us,
                duration_us: plan_trace_duration_us(original_plan),
                original_plan: original_plan.clone(),
            }
        })
        .filter(|template| {
            common.warmup_requests_per_lane.is_some() || !template.plan.graph.nodes.is_empty()
        })
        .collect::<Vec<_>>();
    Ok(Some(PreparedPressureRecycle {
        identity_scope: aiperf_core::dispatch::identity::IdentityScope::local_declared(
            "graph-pressure",
        ),
        templates: Rc::new(templates),
        duration_ns: 0,
        lane_target,
        // Bound live lanes to concurrency — not the corpus size.
        session_limit: Some(u64::try_from(lane_target).context("graph concurrency exceeds u64")?),
        // Clamp lanes to the spawnable corpus when wrap is disabled.
        recycle_bounded: false,
        t_star,
        prime_once: common.warmup_requests_per_lane.is_none(),
        requests_per_lane: common.warmup_requests_per_lane,
        trace_instances,
    }))
}

/// What one pressure lane decides to do next.
///
/// The engine owns the live half: it executes a dispatched program on its
/// placement, sleeps a requested backoff on the injected clock, and latches
/// external cancellation. This driver owns the decision half — which template
/// the lane draws, whether it primes or continues a primed conversation, how
/// much request quota remains, and whether the lane issues anything else.
///
/// The dispatch variant carries a whole trace program by value: one decision
/// per trace, so boxing it would add an allocation on every issued trace
/// without reducing any retained state.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum PressureLaneStep {
    /// Issue this trace now.
    Dispatch(PressureLaneDispatch),
    /// Draw again immediately: the last draw produced no dispatchable nodes.
    Retry,
    /// Issue nothing more.
    Finished,
}

/// One admitted pressure instance and the ledger row the engine registers
/// before dispatch.
#[derive(Debug)]
pub struct PressureLaneDispatch {
    /// The trace program to execute.
    pub program: GraphTraceProgram,
    /// The lane identity recorded before dispatch, so terminal returns
    /// attribute to this lane.
    pub identity: GraphLaneIdentity,
}

/// The executed instance's outcome kind, as the decision driver needs it.
///
/// The engine maps its transport result to this, so the driver never names an
/// execution or report type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureLaneReturn {
    /// The trace completed.
    Completed,
    /// The trace returned a drain cancellation.
    Cancelled,
    /// The trace failed for another reason.
    Failed,
}

/// The lane's state after one executed instance.
#[derive(Debug, Default)]
pub struct PressureLaneOutcome {
    /// Sleep this long before asking the driver for the next step.
    pub backoff_ns: Option<i64>,
    /// The lane will issue nothing more.
    pub finished: bool,
}

/// Why a pressure lane cannot continue planning.
#[derive(Debug)]
pub enum PressureLaneFault {
    /// The lane could not mint a trace instance ordinal.
    InstanceOrdinal(GraphWorkloadError),
    /// The shared admission mint refused the instance identity.
    Identity(String),
    /// The lane's generation counter is exhausted.
    GenerationOverflow,
}

/// One lane's warmup issue state machine.
///
/// Every input that only a live run knows (the clock reading, the deadline, the
/// cancellation latch and the executed result) is a parameter; the driver
/// performs no I/O and holds no handle to a placement.
pub struct PressureLaneDriver {
    lane: u64,
    n: usize,
    templates: Rc<Vec<PressureTemplate>>,
    draw: Rc<PressureDraw>,
    t_star: TStarWindow,
    prime_once: bool,
    requests_per_lane: Option<u32>,
    trace_instances: GraphTraceInstanceSequence,
    identity_scope: IdentityScope,
    next_index: Rc<Cell<u64>>,
    lane_plans: Rc<RefCell<HashMap<(usize, u64), GraphTracePlan>>>,
    template_index: usize,
    generation: u64,
    remaining_requests: Option<u64>,
    is_primer: bool,
    used_remainder: bool,
    primed_identity: Option<String>,
    /// Session-bounded pressure admits at most this many non-empty roots across
    /// all lanes. Quota mode instead counts requests per lane and must not
    /// consume a session when continuing its primed conversation.
    remaining_sessions: Option<Rc<Cell<u64>>>,
    consecutive_errors: i32,
    /// The corpus/template advance belongs after the engine's backoff sleep,
    /// so it is applied at the start of the next step, not when the result is
    /// observed.
    advance_pending: bool,
    finished: bool,
}

impl PressureLaneDriver {
    /// Build one lane's driver; the caller supplies its pass-0 template.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lane: u64,
        start_template: usize,
        templates: Rc<Vec<PressureTemplate>>,
        draw: Rc<PressureDraw>,
        t_star: TStarWindow,
        prime_once: bool,
        requests_per_lane: Option<u32>,
        trace_instances: GraphTraceInstanceSequence,
        identity_scope: IdentityScope,
        next_index: Rc<Cell<u64>>,
        lane_plans: Rc<RefCell<HashMap<(usize, u64), GraphTracePlan>>>,
        remaining_sessions: Option<Rc<Cell<u64>>>,
    ) -> Self {
        Self {
            lane,
            n: templates.len(),
            templates,
            draw,
            t_star,
            prime_once,
            requests_per_lane,
            trace_instances,
            identity_scope,
            next_index,
            lane_plans,
            template_index: start_template,
            generation: 0,
            remaining_requests: requests_per_lane.map(u64::from),
            is_primer: true,
            used_remainder: false,
            primed_identity: None,
            remaining_sessions,
            consecutive_errors: 0,
            advance_pending: false,
            finished: false,
        }
    }

    /// The lane index this driver issues for.
    pub fn lane(&self) -> u64 {
        self.lane
    }

    /// The next undrawn corpus position after every lane's draws so far.
    pub fn corpus_cursor(&self) -> u64 {
        self.next_index.get()
    }

    /// Whether the lane will issue nothing more.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Decide the lane's next action. `cancelled` is the external stop latch.
    pub fn next_step(&mut self, cancelled: bool) -> Result<PressureLaneStep, PressureLaneFault> {
        if self.finished || cancelled {
            self.finished = true;
            return Ok(PressureLaneStep::Finished);
        }
        if self.advance_pending {
            self.advance_cursor();
            self.advance_pending = false;
        }
        // Borrow the shared template table through a local handle so the lane
        // state stays mutable while the template is in use.
        let templates = Rc::clone(&self.templates);
        let template = &templates[self.template_index];
        let instance_ordinal = self
            .trace_instances
            .take()
            .map_err(PressureLaneFault::InstanceOrdinal)?;
        let instance_id = pressure_instance_id(
            &self.identity_scope,
            &template.template_id,
            self.lane,
            self.generation,
            instance_ordinal,
        )
        .map_err(|error| PressureLaneFault::Identity(error.to_string()))?;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(PressureLaneFault::GenerationOverflow)?;
        // Resolve this lane's salted snapshot instant.
        let lane_t_star_us = sample_lane_tstar(template, self.lane, self.t_star);
        // Prime and register the graph at the same lane `t*`.
        let mut plan = pressure_plan_for_lane(
            &templates,
            self.template_index,
            self.lane,
            lane_t_star_us,
            self.t_star,
            &self.lane_plans,
        );
        let mut node_count = plan.graph.llm_node_count();
        if self.is_primer && node_count == 0 && self.requests_per_lane.is_some() {
            // A lane with no pre-t* boundary still receives its quota from its
            // original graph rather than spinning on an empty primer rewrite.
            self.is_primer = false;
            plan = template.original_plan.clone();
            node_count = plan.graph.llm_node_count();
        }
        let mut register_t_star_us = lane_t_star_us;
        // Wire identity of the session this instance continues, if any.
        let mut request_identity = None;
        if !self.is_primer && self.requests_per_lane.is_some() {
            if self.remaining_requests == Some(0) {
                self.finished = true;
                return Ok(PressureLaneStep::Finished);
            }
            let (recycle_plan, origin) =
                quota_recycle_plan(template, lane_t_star_us, self.used_remainder);
            plan = recycle_plan;
            register_t_star_us = origin;
            if !self.used_remainder {
                // The remainder continues the primed conversation, so it keeps
                // the primer's correlation id, cache-bust marker and routing
                // ordinal and reaches the prefix KV the primer built. Every
                // later recycle is a fresh root under its own identity.
                request_identity = self.primed_identity.take();
            }
            self.used_remainder = true;
            node_count = plan.graph.llm_node_count();
            for node in Arc::make_mut(&mut plan.graph.nodes)
                .values_mut()
                .filter_map(|node| node.as_llm_mut())
            {
                node.max_tokens = Some(1);
            }
        }
        if node_count == 0 {
            if self.requests_per_lane.is_some() {
                // A quota lane's remainder is empty only when there is nothing
                // left to send; drawing again would rebuild the same empty
                // plan with no await point.
                self.finished = true;
                return Ok(PressureLaneStep::Finished);
            }
            self.advance_cursor();
            return Ok(PressureLaneStep::Retry);
        }
        if let Some(remaining) = &self.remaining_sessions {
            let remaining_count = remaining.get();
            if remaining_count == 0 {
                self.finished = true;
                return Ok(PressureLaneStep::Finished);
            }
            remaining.set(remaining_count - 1);
        }
        plan.trace.id = instance_id.clone();
        let mut program = GraphTraceProgram::static_graph(plan);
        program.request_identity = request_identity.clone();
        if !self.is_primer
            && let Some(remaining) = self.remaining_requests
        {
            program.driver = program.driver.with_request_limit(remaining);
        }
        if self.is_primer && self.requests_per_lane.is_some() {
            self.primed_identity = Some(instance_id.clone());
        }
        Ok(PressureLaneStep::Dispatch(PressureLaneDispatch {
            program,
            identity: GraphLaneIdentity {
                template_trace_id: template.template_id.clone(),
                template_occurrence: template.template_occurrence,
                instance_id,
                request_identity,
                t_star_us: register_t_star_us,
            },
        }))
    }

    /// Fold one executed instance's result into the lane's issue state.
    ///
    /// `issued_nodes` is the engine's dispatch-bounded request count. Unlike a
    /// record-drain ledger, it is already known when the execution receipt
    /// arrives. Charging that bound on an indeterminate failure is deliberate:
    /// the lane must not issue beyond its quota when fewer returns are unknown.
    pub fn observe_result(
        &mut self,
        returned: PressureLaneReturn,
        issued_nodes: u64,
        now_ns: i64,
        deadline_ns: i64,
        cancelled: bool,
    ) -> PressureLaneOutcome {
        if self.finished {
            return PressureLaneOutcome {
                backoff_ns: None,
                finished: true,
            };
        }
        if !self.is_primer
            && let Some(remaining) = self.remaining_requests
        {
            self.remaining_requests = Some(remaining.saturating_sub(issued_nodes));
        }
        let cancelled_return = returned == PressureLaneReturn::Cancelled;
        match returned {
            PressureLaneReturn::Completed => self.consecutive_errors = 0,
            PressureLaneReturn::Cancelled => {}
            PressureLaneReturn::Failed => {
                self.consecutive_errors = self.consecutive_errors.saturating_add(1);
            }
        }
        // A quota lane's next instance replays the same template's post-t*
        // remainder, so the corpus cursor does not advance here.
        let continues_primed_conversation = self.is_primer && self.requests_per_lane.is_some();
        if self.is_primer {
            self.is_primer = false;
        } else if self.remaining_requests == Some(0) {
            self.finished = true;
        }
        if self.prime_once
            || cancelled
            || cancelled_return
            || (self.requests_per_lane.is_none() && now_ns >= deadline_ns)
        {
            self.finished = true;
        }
        let backoff_ns = if !self.finished && self.consecutive_errors > 0 {
            let backoff_s = (0.25 * 2f64.powi(self.consecutive_errors)).min(5.0);
            Some((backoff_s * 1_000_000_000.0) as i64)
        } else {
            None
        };
        if !self.finished && !continues_primed_conversation {
            self.advance_pending = true;
        }
        PressureLaneOutcome {
            backoff_ns,
            finished: self.finished,
        }
    }

    /// Whether the lane stops after an error backoff sleep.
    ///
    /// The decision stays here so the engine only reads the clock and sleeps.
    pub fn should_stop_after_backoff(
        &self,
        now_ns: i64,
        deadline_ns: i64,
        cancelled: bool,
    ) -> bool {
        cancelled || (self.requests_per_lane.is_none() && now_ns >= deadline_ns)
    }

    /// Advance the shared corpus cursor and this lane's template.
    fn advance_cursor(&mut self) {
        let drawn = self.next_index.get();
        self.next_index.set(drawn.saturating_add(1));
        self.template_index = self.draw.index(drawn, self.n);
    }
}

/// The warmup lane set resolved from one prepared pressure recycle.
pub struct PressureLaneSet {
    /// One decision driver per pass-0 lane, in lane order.
    pub drivers: Vec<PressureLaneDriver>,
    /// Next undrawn corpus position after pass-0 assignment.
    pub corpus_cursor: u64,
}

/// Why a pressure lane set could not be resolved.
#[derive(Debug)]
pub enum PressureLanePlanFault {
    /// The pass-0 lane count does not fit `u64`.
    LaneCount,
    /// A lane's per-lane instance sequence could not be split.
    Identity(GraphWorkloadError),
}

/// Resolve the warmup lane set: one shared corpus draw, the pass-0 assignment,
/// the shared cursor and one decision driver per lane.
///
/// `None` means the corpus holds no templates, which leaves the phase on the
/// single-pass workload path.
pub fn plan_pressure_lanes(
    prepared: &PreparedPressureRecycle,
) -> Result<Option<PressureLaneSet>, PressureLanePlanFault> {
    let n = prepared.templates.len();
    if n == 0 {
        return Ok(None);
    }
    let lanes = pressure_resolve_lane_count(
        prepared.lane_target,
        n,
        prepared.session_limit,
        prepared.recycle_bounded,
    );
    // Share one draw so shuffle and random permutations persist across lanes.
    let draw = Rc::new(PressureDraw::from_window(prepared.t_star));
    // Share lane rewrites between spawnability checks and dispatch.
    let lane_plans = Rc::new(RefCell::new(HashMap::new()));
    let (pass0, cursor) = if prepared.requests_per_lane.is_some() {
        (
            (0..lanes).map(|lane| draw.index(lane as u64, n)).collect(),
            lanes as u64,
        )
    } else {
        pressure_resolve_pass0_lanes(
            &prepared.templates,
            lanes,
            &draw,
            prepared.t_star,
            &lane_plans,
        )
    };
    // One event loop owns the shared recycle cursor.
    let next_index = Rc::new(Cell::new(cursor));
    // Session-bounded pressure admits at most this many non-empty roots across
    // all lanes; quota mode counts requests per lane instead.
    let remaining_sessions = prepared
        .requests_per_lane
        .is_none()
        .then(|| {
            prepared
                .session_limit
                .map(|limit| Rc::new(Cell::new(limit)))
        })
        .flatten();
    let lane_count = u64::try_from(pass0.len()).map_err(|_| PressureLanePlanFault::LaneCount)?;
    // Split once, before any await. These sequences replace the shared
    // pressure counter; the corpus cursor above remains shared.
    let lane_instances = (0..lane_count)
        .map(|lane| prepared.trace_instances.for_lane(lane, lane_count))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PressureLanePlanFault::Identity)?;
    let drivers = pass0
        .iter()
        .zip(lane_instances)
        .enumerate()
        .map(|(lane_index, (&start_template, trace_instances))| {
            PressureLaneDriver::new(
                lane_index as u64,
                start_template,
                prepared.templates.clone(),
                draw.clone(),
                prepared.t_star,
                prepared.prime_once,
                prepared.requests_per_lane,
                trace_instances,
                prepared.identity_scope.clone(),
                next_index.clone(),
                lane_plans.clone(),
                remaining_sessions.clone(),
            )
        })
        .collect();
    Ok(Some(PressureLaneSet {
        drivers,
        corpus_cursor: next_index.get(),
    }))
}

#[cfg(test)]
mod tests;

/// Focused coverage of the extended cache-pressure pairing in
/// [`build_pressure_recycle`]: surviving warmup plans pair with their own
/// originals by `trace.id`, and an unpaired survivor fails instead of
/// silently taking a neighbour's graph.
#[cfg(test)]
mod recycle_pairing_tests {
    use super::*;
    use aiperf_core::model::graph::model::ExecutableGraphNode;

    /// A two-node chain whose replayable span is `arrival_offset_us`. The
    /// pre-t* node's output distinguishes graphs that share a trace id.
    fn arrival_plan(id: &str, arrival_offset_us: u64) -> GraphTracePlan {
        use aiperf_core::model::graph::model::{GraphRecord, LlmNode, StaticEdge};
        use std::collections::BTreeMap;

        let node = |output: String, arrival: u64| {
            let mut metadata = BTreeMap::new();
            metadata.insert("arrival_offset_us".to_owned(), serde_json::json!(arrival));
            metadata.insert(
                "conversation_id".to_owned(),
                serde_json::json!("conversation"),
            );
            LlmNode {
                output,
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata,
            }
        };
        let edge = |source: &str, target: &str| StaticEdge {
            source: source.to_owned(),
            target: target.to_owned(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        };
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "n_pre".to_owned(),
            ExecutableGraphNode::Llm(node(format!("pre-{arrival_offset_us}"), 0)),
        );
        nodes.insert(
            "n_0".to_owned(),
            ExecutableGraphNode::Llm(node(
                format!("final-{arrival_offset_us}"),
                arrival_offset_us,
            )),
        );
        GraphTracePlan {
            graph: GraphRecord {
                nodes: nodes.into(),
                edges: vec![edge("START", "n_pre"), edge("n_pre", "n_0")],
                ..Default::default()
            },
            trace: TraceRecord {
                id: id.to_owned(),
                graph_ref: None,
                initial_state: Default::default(),
            },
            arrival_offset_ns: None,
        }
    }

    fn pressure_warmup_phase(duration_s: f64) -> PhaseSpec {
        serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": "warmup",
            "exclude_from_results": true,
            "concurrency": 1,
            "agentic_cache_warmup_duration": duration_s,
        }))
        .expect("a warmup cache-pressure phase")
    }

    fn half_window() -> TStarWindow {
        TStarWindow {
            start_min_ratio: 0.5,
            start_max_ratio: 0.5,
            random_seed: 0,
            ..TStarWindow::default()
        }
    }

    #[test]
    fn pressure_templates_pair_by_trace_id_not_position() {
        let originals = vec![
            arrival_plan("a", 1_000_000),
            arrival_plan("b", 2_000_000),
            arrival_plan("c", 3_000_000),
        ];
        // A's t* snapshot is absent, so only B and C survive. A positional
        // zip would pair B with A and C with B; the surviving warmup plans are
        // separate objects from their originals, as a t* split produces.
        let warmup_plans = vec![arrival_plan("b", 500_000), arrival_plan("c", 1_500_000)];
        let phase = pressure_warmup_phase(2.0);
        let window = half_window();
        let prepared = build_pressure_recycle(
            &warmup_plans,
            &originals,
            &[0, 0, 0],
            &phase,
            phase.common(),
            window,
            GraphTraceInstanceSequence::default(),
        )
        .expect("matching originals pair without error")
        .expect("an extended cache-pressure warmup prepares a recycle");
        let templates = prepared.templates.as_slice();
        assert_eq!(templates.len(), 2);
        for (index, template) in templates.iter().enumerate() {
            let original = &originals[index + 1];
            assert_eq!(template.template_id, original.trace.id);
            assert_eq!(template.original_plan.trace.id, template.template_id);
            assert!(
                Arc::ptr_eq(&template.original_plan.graph.nodes, &original.graph.nodes),
                "template {index} must keep its own original graph"
            );
            assert!(
                Arc::ptr_eq(&template.plan.graph.nodes, &warmup_plans[index].graph.nodes),
                "template {index} must keep its own surviving warmup graph"
            );
            assert_eq!(template.duration_us, plan_trace_duration_us(original));
            assert_eq!(template.t_star_us, sample_plan_tstar(original, window));
        }
        // The exact pairs a positional zip would have produced: B would carry
        // A's 1_000_000 us span and C would carry B's 2_000_000 us span.
        assert_eq!(templates[0].duration_us, 2_000_000.0);
        assert_ne!(
            templates[0].duration_us,
            plan_trace_duration_us(&originals[0])
        );
        assert_eq!(templates[1].duration_us, 3_000_000.0);
        assert_ne!(
            templates[1].duration_us,
            plan_trace_duration_us(&originals[1])
        );
    }

    #[test]
    fn duplicate_trace_ids_keep_occurrence_graphs_for_higher_lane_tstar() {
        let originals = vec![
            arrival_plan("duplicate", 2_000_000),
            arrival_plan("duplicate", 6_000_000),
        ];
        let warmup_plans = vec![
            arrival_plan("duplicate", 500_000),
            arrival_plan("duplicate", 1_000_000),
        ];
        let phase = pressure_warmup_phase(2.0);
        let window = half_window();
        let prepared = build_pressure_recycle(
            &warmup_plans,
            &originals,
            &[0, 1],
            &phase,
            phase.common(),
            window,
            GraphTraceInstanceSequence::default(),
        )
        .expect("duplicate ids retain occurrence-paired originals")
        .expect("an extended cache-pressure warmup prepares a recycle");
        let templates = prepared.templates.as_slice();
        let cache = RefCell::new(HashMap::new());

        for (index, template) in templates.iter().enumerate() {
            assert!(
                Arc::ptr_eq(
                    &template.original_plan.graph.nodes,
                    &originals[index].graph.nodes
                ),
                "occurrence {index} must not inherit the last same-id graph"
            );
            let lane = index as u64 + 1;
            let lane_t_star_us = sample_lane_tstar(template, lane, window);
            assert!(lane_t_star_us > 0.0);
            assert_eq!(lane_t_star_us, template.duration_us * 0.5);
            let higher_lane =
                pressure_plan_for_lane(templates, index, lane, lane_t_star_us, window, &cache);
            let actual_output = higher_lane
                .graph
                .nodes
                .get("n_pre")
                .and_then(ExecutableGraphNode::as_llm)
                .expect("the occurrence's pre-t* node survives")
                .output
                .as_str();
            let expected_output = originals[index]
                .graph
                .nodes
                .get("n_pre")
                .and_then(ExecutableGraphNode::as_llm)
                .expect("the original has a pre-t* node")
                .output
                .as_str();
            assert_eq!(
                actual_output, expected_output,
                "a higher lane must rewrite occurrence {index}'s own graph"
            );

            // Lane zero under a nonzero window and every lane under the default
            // [0,0] window keep the already-split warmup plan, unchanged.
            for (default_lane, default_window) in [(0, window), (lane, TStarWindow::default())] {
                let default_plan = pressure_plan_for_lane(
                    templates,
                    index,
                    default_lane,
                    lane_t_star_us,
                    default_window,
                    &cache,
                );
                assert!(
                    Arc::ptr_eq(&default_plan.graph.nodes, &warmup_plans[index].graph.nodes),
                    "the default route must retain occurrence {index}'s warmup graph"
                );
            }
        }
    }

    #[test]
    fn pressure_templates_error_when_a_warmup_plan_has_no_original() {
        let originals = vec![arrival_plan("a", 1_000_000), arrival_plan("b", 2_000_000)];
        // "missing" survives the split but has no retained original; a
        // positional zip would silently hand it B's graph instead.
        let warmup_plans = vec![arrival_plan("b", 500_000), arrival_plan("missing", 700_000)];
        let phase = pressure_warmup_phase(2.0);
        let error = build_pressure_recycle(
            &warmup_plans,
            &originals,
            &[0, 0],
            &phase,
            phase.common(),
            half_window(),
            GraphTraceInstanceSequence::default(),
        )
        .err()
        .expect("a warmup plan with no original cannot be paired");
        let message = error.to_string();
        assert!(message.contains("\"missing\""), "{message}");
        assert!(
            message.contains("has no original plan in the retained corpus"),
            "{message}"
        );
    }
}
