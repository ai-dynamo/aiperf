// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical per-instance dispatch driver for AgentX agentic replay.
//!
//! One [`Driver`] per phase drives the lane table's realized
//! [`TreeInstance`]s against the
//! shared [`ScheduledRuntime`]:
//!
//! - Dispatch timing anchors on ORIGINAL recorded indices: a stream's next
//!   dispatch is `max(0, ts[cursor] - tree_origin)` against the phase anchor at
//!   phase start, and later continuations fire at the actual prior return plus
//!   the recorded end-to-start `delay_ms` (oracle `_dispatch_next_turn`).
//!   Accelerated pressure zeroes idle delays —
//!   never dependency, spawn, or join readiness.
//! - Every issued turn goes through the instance's native tree-owner lease
//!   (`issue_tree_turn`); quota charging, `observe_issued`, cursor-visible
//!   effects, and SPAWN-overlap child dispatch happen ONLY after the lease
//!   admits the issue (returns an admission receipt). Refused admission consumes
//!   nothing; member dispatches settle terminally, while joins retain their
//!   separate refusal disposition (oracle `TurnAdmission` semantics).
//! - The per-phase [`ReplayGate`] carries REAL cross-stream predecessors
//!   inferred from the tree's original recorded intervals and is seeded with
//!   every reachable stream's completed prefix; turns submit to the gate BEFORE
//!   transport issuance and are retained until their frontier completes.
//! - Joins release at `max(recorded deadline, actual child completion)`: a
//!   parked parent needs its deadline elapsed AND every required child
//!   occurrence terminal; a zero deadline still requires the children (oracle
//!   `PendingBranchJoin.can_release`).

#[path = "drive/pressure.rs"]
mod pressure;

#[cfg(test)]
#[path = "drive/idle_activity_balance_tests.rs"]
mod idle_activity_balance_tests;

#[cfg(test)]
#[path = "drive/branch_ledger_event_tests.rs"]
mod branch_ledger_event_tests;

#[cfg(test)]
#[path = "drive/quota_recycle_handoff_tests.rs"]
mod quota_recycle_handoff_tests;

#[cfg(test)]
#[path = "drive/cache_bust_export_tests.rs"]
mod cache_bust_export_tests;

#[cfg(test)]
#[path = "drive/continuation_timing_tests.rs"]
mod continuation_timing_tests;

#[cfg(test)]
#[path = "drive/spawnable_recycle_tests.rs"]
mod spawnable_recycle_tests;

#[cfg(test)]
#[path = "drive/loop_slice_tests.rs"]
mod loop_slice_tests;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use crate::agentx::handoff::finish_accelerated;
use crate::agentx::replay_gate::ReplayGate;
use crate::timing::phase::SessionEnd;
use {
    crate::agentx::replay_dependencies::RecordedTurnInterval,
    crate::agentx::replay_dependencies::ReplayResumeBoundary,
    crate::agentx::replay_dependencies::ReplayTurnKey,
    crate::agentx::replay_dependencies::infer_cross_stream_predecessors,
    crate::agentx::replay_dependencies::weka_replay_dependency_scope,
};
use {crate::timing::scheduler::LocalTask, crate::timing::scheduler::LocalTaskScheduler};

use crate::multiturn::ConversationSource;
use crate::scheduling::agentic_tree::AgenticLanePlan;
use crate::scheduling::scheduled::ScheduledRuntime;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::report::oracle_log::phase::{TraceIdleWatchdog, TraceIdleWatchdogDecision};
use {
    crate::scheduling::scheduled::tree_owner::TreeOwnerAdmissionError,
    crate::scheduling::scheduled::tree_owner::TreeOwnerCloseStatus,
};

use crate::phase_decision::agentic_replay::ledger::AgenticBranchLedger;
use {
    crate::phase_decision::agentic_replay::AgenticPhase,
    crate::phase_decision::agentic_replay::NS_PER_MS,
    crate::phase_decision::agentic_replay::SYSTEM_IDLE_GROUP,
    crate::phase_decision::agentic_replay::SystemIdleObserver,
};
use {
    crate::phase_decision::agentic_replay::instance::FirstDisposition,
    crate::phase_decision::agentic_replay::instance::InstanceBook,
    crate::phase_decision::agentic_replay::instance::MemberState,
    crate::phase_decision::agentic_replay::instance::ParkedTurn,
    crate::phase_decision::agentic_replay::instance::RegistrationOrigin,
    crate::phase_decision::agentic_replay::instance::TreeInstance,
    crate::phase_decision::agentic_replay::instance::TreeShape,
};

/// Static dependencies, independent of phase admission and live gate state.
pub(super) type ReplayPredecessors = BTreeMap<ReplayTurnKey, Vec<ReplayTurnKey>>;

/// Infer the recorded interval graph without touching the runtime or frontier.
pub(super) fn prepare_predecessors(shapes: &[TreeShape]) -> ReplayPredecessors {
    let mut predecessors = BTreeMap::new();
    for shape in shapes.iter().filter(|shape| shape.replay_dependencies) {
        // Tree membership controls leases, branch causality, and joins;
        // it is wider than a captured agent's recorded interval graph.
        // Partition only inference, using the source-owned oracle rule.
        let mut by_scope: BTreeMap<String, Vec<RecordedTurnInterval>> = BTreeMap::new();
        for (template, turns) in &shape.intervals {
            let scope = weka_replay_dependency_scope(template, &shape.root);
            by_scope
                .entry(scope)
                .or_default()
                .extend(turns.iter().map(|interval| RecordedTurnInterval {
                    key: ReplayTurnKey {
                        conversation_id: template.clone(),
                        turn_index: interval.turn_index as i64,
                    },
                    stream_id: template.clone(),
                    start_ms: interval.timestamp_ms,
                    api_time_ms: interval.api_time_ms,
                }));
        }
        for intervals in by_scope.values() {
            predecessors.extend(infer_cross_stream_predecessors(intervals));
        }
    }
    predecessors
}

/// An initial member whose logical cutoff custody exists before timer enrollment.
pub(super) struct PreparedInitialMember {
    pub(super) lane: usize,
    pub(super) occurrence: usize,
    pub(super) root_uuid: uuid::Uuid,
    pub(super) root_id: std::rc::Rc<str>,
    pub(super) next_index: usize,
    pub(super) target_ns: i64,
    pub(super) due_at_anchor: bool,
    pub(super) join_deadline: Option<Rc<Cell<bool>>>,
}

/// Per-phase driver knobs.
#[derive(Clone)]
pub struct DriveConfig {
    /// Which phase this drive runs.
    pub phase: AgenticPhase,
    /// Baseline primer pass: no chaining, no branch spawning, quota-free,
    /// gate-inactive eager issue.
    pub priming: bool,
    /// Chain continuations after a non-final return.
    pub chain: bool,
    /// Zero recorded idle delays (accelerated pressure); causality is kept.
    pub zero_idle: bool,
    /// Build options applied to every turn build this phase (warmup
    /// representation / recorded output cap) before body emission.
    pub build_options: aiperf_core::dispatch::turn::TurnBuildOptions<'static>,
    /// Per-lane pressure quota of additional admitted requests (primers
    /// excluded); stable across the lane's members and recycles.
    pub quota_per_lane: Option<u32>,
    /// Recycle a drained lane into the next shared-sampler root.
    pub recycle_on_drain: bool,
    /// Activate the replay barrier gate (profiling and pressure; the baseline
    /// primer pass issues eagerly, matching the oracle's pre-activation path).
    pub gate_active: bool,
    /// DAG-scoped fail-fast opt-in (`AIPERF_DAG_FAIL_FAST`, default false);
    /// see `TreeInstance::fail_fast_abort_parent`.
    pub fail_fast: bool,
}

/// Name of the environment variable backing the DAG-scoped fail-fast opt-in.
///
/// @env type: bool
/// @env default: const
/// @env description: DAG-scoped fail-fast for recorded-agent replay, mirroring Python AIPerf's `AIPERF_DAG_FAIL_FAST`. When true, a final child error drops the joins its parent has at that moment (a parent already blocked on a join never resumes; a later turn gated only by branches the parent fires afterwards still gates normally, but a turn that also joins a branch fired before the error is never issued, as in Python AIPerf) and detaches every other live child of that parent from join and child accounting, incrementing `parents_failed_due_to_child_error` once. Detached children keep dispatching their own turns, except a turn the replay gate orders behind the abandoned parent's join turn, which is never issued: such a child stalls until the phase ends. An abandoned parent that its own parent later joins on keeps that join, and its tree, open until the phase ends (as in Python AIPerf). Unrelated roots keep running and no in-flight request is cancelled (Python AIPerf's `abort_session` is a no-op). False keeps the ordinary child-done join path, where the error is counted in `children_errored` and the join releases normally. Parsed with Python AIPerf's Pydantic boolean spellings (`1`/`true`/`t`/`yes`/`y`/`on` and `0`/`false`/`f`/`no`/`n`/`off`, case-insensitive, no trimming); unset means false, and an unrecognized or non-Unicode value fails the run before it starts, as Python AIPerf's settings validation does. Read once per agentic phase at plan construction.
const DAG_FAIL_FAST_ENV: &str = "AIPERF_DAG_FAIL_FAST";
const DEFAULT_DAG_FAIL_FAST: bool = false;

/// Reads the DAG-scoped fail-fast opt-in from `AIPERF_DAG_FAIL_FAST`: unset is
/// false (the pinned oracle's `Environment.DAG.FAIL_FAST` default), and an
/// unrecognized or non-Unicode value is an error, so a typo cannot silently
/// run the strict policy off.
pub fn dag_fail_fast_from_env() -> Result<bool, aiperf_core::env::EnvError> {
    dag_fail_fast_from_value(aiperf_core::env::read_raw(DAG_FAIL_FAST_ENV)?.as_deref())
}

/// Interprets an already-read `AIPERF_DAG_FAIL_FAST` value, so the accepted
/// spellings and the default are testable without mutating the process
/// environment.
fn dag_fail_fast_from_value(value: Option<&str>) -> Result<bool, aiperf_core::env::EnvError> {
    value.map_or(Ok(DEFAULT_DAG_FAIL_FAST), |value| {
        aiperf_core::env::parse_python_bool(
            DAG_FAIL_FAST_ENV,
            value,
            aiperf_core::env::BoolValueRedaction::Expose,
        )
    })
}

/// Only child dispatches install refusal cleanup in the oracle. A released
/// join, including a nested parent's turn, never truncates its parent on refusal.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DispatchKind {
    Member,
    Join,
}

/// Source batches may use quota-ready work; return continuations retain the
/// replay timer's deferral behind the return-child dispatch batch.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DispatchScheduling {
    QuotaPressureReady,
    ReplayTimer,
}

/// A turn retained behind the replay barrier, parked by its full dispatch
/// context while the gate holds its key.
struct ParkedDispatch {
    kind: DispatchKind,
    lane: usize,
    occurrence: usize,
    turn: ParkedTurn,
    scheduled_ns: i64,
}

/// Remove queued recycle custody even when its scheduler task is cancelled unpolled.
struct PendingRecycle {
    pending: Rc<RefCell<HashSet<(usize, uuid::Uuid)>>>,
    key: (usize, uuid::Uuid),
}

impl Drop for PendingRecycle {
    fn drop(&mut self) {
        self.pending.borrow_mut().remove(&self.key);
    }
}

#[cfg(test)]
#[derive(Clone, Debug)]
enum GateReleaseEvent {
    Enter {
        cursor: usize,
        released: usize,
        parked: usize,
        gate_pending: usize,
    },
    Dequeued {
        conversation: String,
        before: usize,
        after: usize,
    },
    Queued(String),
    Polled(String),
}

#[cfg(test)]
#[derive(Default)]
struct GateReleaseProbe {
    events: RefCell<Vec<GateReleaseEvent>>,
    changed: tokio::sync::Notify,
}

/// Deferred at-issue SPAWN child: `(lane, child occurrence, delay_ms,
/// admitted_ns)`.
type PendingIssueChild = (usize, usize, f64, i64);

/// Deferred at-issue SPAWN children keyed by parent turn uuid.
type PendingIssueChildren = RefCell<HashMap<uuid::Uuid, Vec<PendingIssueChild>>>;

macro_rules! emit_trace_idle_watchdog {
    ($root:expr, $decision:expr $(,)?) => {
        aiperf_core::oracle_log!(TraceIdleWatchdog {
            root: $root,
            decision: $decision,
        })
    };
}

/// Stable request-domain bytes, prepared once per driver/source scope.
fn request_identity_phase(scope: &str, phase: AgenticPhase, priming: bool) -> String {
    let phase = match phase {
        AgenticPhase::Warmup => "Warmup",
        AgenticPhase::Profiling => "Profiling",
    };
    format!(
        "{scope}:{phase}:{}",
        if priming { "primer" } else { "replay" }
    )
}

/// Which loop lanes still owe their measured slice (oracle
/// `_lanes_in_slice`). Profiling of a loop plan only.
struct LoopSlices {
    /// Lanes that have not yet replayed past the end of their slice.
    in_slice: RefCell<std::collections::BTreeSet<usize>>,
    /// Every lane of the plan, for the unfinished-slice warning.
    total: usize,
    /// Requests each lane has sent inside its slice, for the native-only
    /// diagnostic when a lane passes its slice having measured nothing.
    measured: RefCell<Vec<u64>>,
    /// Source turns `(conversation, turn index)` already reported as having no
    /// loop place: the warning fires once per source turn, not on every lap.
    unplaced_warned: RefCell<std::collections::BTreeSet<(String, usize)>>,
}

/// The per-phase canonical driver.
pub struct Driver {
    runtime: Rc<ScheduledRuntime>,
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    book: Rc<RefCell<InstanceBook>>,
    shapes: Rc<Vec<TreeShape>>,
    plan: std::sync::Arc<AgenticLanePlan>,
    shape_by_root: Rc<HashMap<String, usize>>,
    gate: Rc<RefCell<ReplayGate>>,
    idle_watchdogs: RefCell<HashMap<String, crate::timing::scheduler::ObserverTaskHandle>>,
    system_idle: Option<Rc<SystemIdleObserver>>,
    /// At-issue SPAWN children awaiting the parent's captured client HTTP
    /// start. Keyed by parent turn uuid; values are
    /// `(lane, child occurrence, delay_ms, admitted_ns)`. Drained by the start
    /// observer, or by the return-path fallback (which reuses the admission
    /// anchor) when the transport cannot report a start.
    pending_issue_children: PendingIssueChildren,
    /// The phase's real branch-event ledger (oracle `BranchOrchestrator.stats`).
    ledger: Rc<RefCell<AgenticBranchLedger>>,
    cfg: DriveConfig,
    /// Fixed request domains for initial, handoff and recycled instances.
    request_identity_phases: HashMap<String, String>,
    phase_complete: Cell<bool>,
    /// Latched when the initial profiling arming loop completes — the same
    /// transition the "Profiling dispatch frontier armed" event reports.
    /// Ordering observers must read this latch instead of the tracing event:
    /// the latch is set by the driver itself, so it does not depend on tracing
    /// delivery at all.
    frontier_armed: Cell<bool>,
    /// Admitted non-priming pressure turns waiting for per-lane send capacity.
    pressure: RefCell<pressure::PressurePacer>,
    /// Lane -> admitted pressure requests (quota mode only).
    quota_used: Rc<RefCell<HashMap<usize, u32>>>,
    /// Live lanes with pressure budget remaining, stable across instance recycling.
    quota_pending_lanes: Cell<usize>,
    /// Latch: every lane reached its quota budget (releases paused).
    quota_budget_latched: Rc<Cell<bool>>,
    /// Queued drain callbacks, keyed by lane AND instance to reject duplicates/stale work.
    pending_recycles: Rc<RefCell<HashSet<(usize, uuid::Uuid)>>>,
    /// Drain latch: no new issuance once set (accelerated duration timer fired).
    pub draining: Rc<Cell<bool>>,
    /// Gate `released` log drain cursor (single-threaded attribution: a
    /// `complete(root)` delta belongs to that root).
    released_cursor: Rc<Cell<usize>>,
    /// Gate-retained turns by (instance root uuid, replay key).
    parked: Rc<RefCell<HashMap<(uuid::Uuid, ReplayTurnKey), ParkedDispatch>>>,
    /// Loop-scenario slice custody; profiling of a loop plan only.
    loop_slices: Option<LoopSlices>,
    #[cfg(test)]
    gate_release_probe: RefCell<Option<Rc<GateReleaseProbe>>>,
    #[cfg(test)]
    first_dispatch_refusals: Cell<usize>,
}

impl Drop for Driver {
    fn drop(&mut self) {
        for (_, handle) in self.idle_watchdogs.get_mut().drain() {
            handle.abort();
        }
    }
}

/// Seed one runtime tree without admitting owners or constructing request bodies.
pub(super) fn seed_replay_root(
    gate: &mut ReplayGate,
    instance: &TreeInstance,
) -> anyhow::Result<()> {
    // Dormant causal cursors must not erase the recorded completed prefix.
    let mut by_template = instance.recorded_prefixes.clone();
    for member in &instance.members {
        let entry = by_template.entry(member.template_id.clone()).or_insert(0);
        *entry = (*entry).max(member.next_index);
    }
    let boundaries = by_template
        .into_iter()
        .map(|(conversation_id, next_turn_index)| ReplayResumeBoundary {
            conversation_id,
            next_turn_index: next_turn_index as i64,
        })
        .collect::<Vec<_>>();
    let root = instance.root_id();
    gate.seed_completed_prefixes(&root, &boundaries)
        .map_err(|error| anyhow::anyhow!("replay gate seed for {root}: {error:?}"))
}

/// Prepare logical replay state before profiling's lifecycle starts.
pub(super) fn prepare_replay_gate(
    book: &InstanceBook,
    predecessors: ReplayPredecessors,
    root_idle_cap_seconds: Option<f64>,
    gate_active: bool,
) -> anyhow::Result<ReplayGate> {
    let mut gate = ReplayGate::with_idle_cap(predecessors, root_idle_cap_seconds);
    if gate_active {
        for instance in book.lanes.iter().flatten() {
            seed_replay_root(&mut gate, instance)?;
        }
        gate.activate();
    }
    Ok(gate)
}

impl Driver {
    /// Install the already-prepared logical gate into the live phase driver.
    // Intentional constructor arity: each argument is a distinct phase
    // dependency; grouping them into a wrapper type would only satisfy the
    // lint without improving the call sites.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        runtime: Rc<ScheduledRuntime>,
        source: Rc<RefCell<Box<dyn ConversationSource>>>,
        book: Rc<RefCell<InstanceBook>>,
        shapes: Rc<Vec<TreeShape>>,
        plan: std::sync::Arc<AgenticLanePlan>,
        system_idle: Option<Rc<SystemIdleObserver>>,
        cfg: DriveConfig,
        ledger: Rc<RefCell<AgenticBranchLedger>>,
        gate: ReplayGate,
    ) -> Rc<Self> {
        let shape_by_root = Rc::new(
            shapes
                .iter()
                .enumerate()
                .map(|(index, shape)| (shape.root.clone(), index))
                .collect::<HashMap<_, _>>(),
        );
        let quota_pending_lanes = if cfg.quota_per_lane.is_some_and(|limit| limit > 0) {
            book.borrow().lanes.iter().flatten().count()
        } else {
            0
        };
        let request_identity_phases = {
            let book = book.borrow();
            std::iter::once(book.identity.phase.as_str())
                .chain(
                    book.lanes
                        .iter()
                        .flatten()
                        .map(|instance| instance.identity.phase.as_str()),
                )
                .map(|scope| {
                    (
                        scope.to_owned(),
                        request_identity_phase(scope, cfg.phase, cfg.priming),
                    )
                })
                .collect()
        };
        let observe_idle_caps = gate.root_idle_gap_cap_seconds().is_some();
        let loop_slices = (cfg.phase == AgenticPhase::Profiling && plan.loop_layout.is_some())
            .then(|| LoopSlices {
                in_slice: RefCell::new((0..plan.lanes.len()).collect()),
                total: plan.lanes.len(),
                measured: RefCell::new(vec![0; plan.lanes.len()]),
                unplaced_warned: RefCell::default(),
            });
        let driver = Rc::new(Self {
            runtime,
            source,
            book,
            shapes,
            plan,
            shape_by_root,
            gate: Rc::new(RefCell::new(gate)),
            idle_watchdogs: RefCell::new(HashMap::new()),
            system_idle,
            pending_issue_children: RefCell::new(HashMap::new()),
            ledger,
            cfg,
            request_identity_phases,
            phase_complete: Cell::new(false),
            frontier_armed: Cell::new(false),
            pressure: RefCell::new(pressure::PressurePacer::default()),
            quota_used: Rc::new(RefCell::new(HashMap::new())),
            quota_pending_lanes: Cell::new(quota_pending_lanes),
            quota_budget_latched: Rc::new(Cell::new(false)),
            pending_recycles: Rc::new(RefCell::new(HashSet::new())),
            draining: Rc::new(Cell::new(false)),
            released_cursor: Rc::new(Cell::new(0)),
            parked: Rc::new(RefCell::new(HashMap::new())),
            loop_slices,
            #[cfg(test)]
            gate_release_probe: RefCell::new(None),
            #[cfg(test)]
            first_dispatch_refusals: Cell::new(0),
        });
        if observe_idle_caps {
            let weak = Rc::downgrade(&driver);
            driver
                .runtime
                .scheduler()
                .set_group_task_observer(Some(Rc::new(move |root_id| {
                    if let Some(driver) = weak.upgrade() {
                        driver.on_grouped_timer_done(root_id);
                    }
                })));
        }
        driver
    }

    pub fn gate(&self) -> &Rc<RefCell<ReplayGate>> {
        &self.gate
    }

    /// The shared instance book.
    pub fn book(&self) -> &Rc<RefCell<InstanceBook>> {
        &self.book
    }

    /// Build a baseline primer before the batch's dispatch anchor is selected.
    /// The original cursor and warmup body options remain unchanged.
    pub fn prepare_primer(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        primer_index: usize,
    ) -> Option<TurnToSend> {
        if self.ensure_session(lane, occurrence).is_none() {
            self.runtime
                .record_fatal_error(anyhow::anyhow!("agentic primer session mint failed"));
            return None;
        }
        let options = self.identity_build_options(lane, occurrence, primer_index)?;
        let turn = {
            let book = self.book.borrow();
            let instance = book.lanes.get(lane).and_then(Option::as_ref)?;
            let member = instance.members.get(occurrence)?;
            let session = member.session.as_ref()?;
            match session.build_turn_at(primer_index, None, options) {
                Ok(turn) => turn,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        template = %member.template_id,
                        index = primer_index,
                        "agentic primer build failed"
                    );
                    self.runtime.record_fatal_error(anyhow::anyhow!(
                        "agentic primer build failed at original turn {primer_index}"
                    ));
                    return None;
                }
            }
        };
        let mut turn = turn;
        if let Some(id) = options.request_id {
            turn.uuid = id;
        }
        self.stamp_identity(lane, occurrence, &mut turn);
        Some(turn)
    }

    /// Enrol a prepared baseline primer at its globally aligned deadline.
    /// Primers never advance cursors, chain, spawn children, or enter the gate.
    pub fn schedule_primer(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: TurnToSend,
        target_ns: i64,
    ) {
        self.schedule_dispatch(
            lane,
            occurrence,
            turn,
            target_ns,
            DispatchScheduling::ReplayTimer,
        );
    }

    /// Open the phase's tree-owner lease for every live lane instance.
    ///
    /// `planned_root_turns` is the hard upper bound of root wires this phase: a
    /// live root's remaining original turns, plus its baseline primer when the
    /// warmup phase re-issues turn `cursor - 1` (a safe upper bound under
    /// quota/duration cuts; early close releases the unissued reservation). A
    /// rootless tree plans zero.
    pub fn open_leases(self: &Rc<Self>) {
        let mut book = self.book.borrow_mut();
        for lane in 0..book.lanes.len() {
            let Some((root_uuid, planned)) = book
                .lanes
                .get(lane)
                .and_then(Option::as_ref)
                // Recycled/refilled instances already hold their lease.
                .filter(|instance| instance.lease.is_none())
                .map(|instance| {
                    let shape = &self.shapes[instance.shape_index];
                    let root = &instance.members[0];
                    let mut planned =
                        shape.root_turn_count().saturating_sub(root.next_index) as u64;
                    if self.cfg.phase == AgenticPhase::Warmup
                        && root.state == MemberState::Live
                        && root.next_index > 0
                    {
                        planned += 1; // the baseline primer re-issues root turn k-1
                    }
                    (instance.root_uuid(), planned)
                })
            else {
                continue;
            };
            match self.runtime.try_open_tree_owner(root_uuid, planned) {
                Ok(lease) => {
                    if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                        instance.lease = Some(lease);
                        // Oracle profiling's acquire_lane_credit(root_pending=true,
                        // session_turns>0): a live root is gated, but another live
                        // snapshot stream is dispatchable. A rootless tree acquires
                        // only the physical owner and reports no semantic start.
                        let shape = &self.shapes[instance.shape_index];
                        let root = &instance.members[0];
                        if self.cfg.phase == AgenticPhase::Profiling
                            && root.state == MemberState::Live
                            && root.next_index < shape.root_turn_count()
                            && instance.waiting_join(shape, 0).is_some()
                            && instance.members.iter().enumerate().any(|(index, member)| {
                                member.state == MemberState::Live
                                    && instance.waiting_join(shape, index).is_none()
                            })
                        {
                            self.runtime.record_root_session_start(&instance.root_id());
                        }
                    }
                }
                // Admission closed (session cap / stop / issuance gate): the
                // lane never starts — an orderly cutoff, not an error.
                Err(TreeOwnerAdmissionError::Refused(_)) => {
                    book.lanes[lane] = None;
                    if self.cfg.quota_per_lane.is_some_and(|limit| {
                        self.quota_used.borrow().get(&lane).copied().unwrap_or(0) < limit
                    }) {
                        self.quota_pending_lanes
                            .set(self.quota_pending_lanes.get() - 1);
                    }
                }
                Err(error) => {
                    self.runtime.record_fatal_error(anyhow::anyhow!(
                        "tree owner admission failed for lane {lane}: {error}"
                    ));
                    return;
                }
            }
        }
    }

    /// Close every instance lease after the phase's logical work and dispatch
    /// timers have drained (a pending close retires on the last callback
    /// settlement).
    pub fn close_leases(self: &Rc<Self>) {
        let end = if self.runtime.has_fatal_error() {
            SessionEnd::Aborted
        } else {
            SessionEnd::Finished
        };
        let mut book = self.book.borrow_mut();
        for instance in book.lanes.iter_mut().flatten() {
            if let Some(lease) = instance.lease.take() {
                let _ = lease.close(end);
            }
        }
    }

    /// Release stopped profiling owners before the phase's return barrier.
    /// Only the real child-stop authority and zero accepted callback holds permit
    /// this; logical unissued cursors are not forged into child completions.
    pub fn retire_stopped_owners(self: &Rc<Self>) {
        let fatal = self.runtime.has_fatal_error();
        if self.cfg.phase != AgenticPhase::Profiling
            || (!fatal && self.runtime.can_send_child_turn())
        {
            return;
        }
        if fatal {
            // Actual phase failure is cancellation authority, not completion
            // evidence. Cancel real work and retire idle owners Aborted without
            // touching the replay gate, member cursors, or branch ledger.
            self.runtime.record_cancellation_intent(
                crate::scheduling::ledger_facts::CancellationScope::PhaseFailure,
            );
            self.runtime.scheduler().cancel_all();
            self.runtime.cancel_outstanding_credits();
        } else {
            // A grace callback may have armed a continuation after cutoff.
            self.runtime.scheduler().cancel_pending();
            self.settle_cutoff();
        }
        let mut retired = Vec::new();
        {
            let mut book = self.book.borrow_mut();
            for instance in book.lanes.iter_mut().flatten() {
                if !instance.lease.as_ref().is_some_and(|lease| lease.is_idle()) {
                    continue;
                }
                let shape = &self.shapes[instance.shape_index];
                let played_out = instance.members.iter().all(|member| {
                    member.session_id.is_none()
                        || member.next_index >= shape.turn_count(&member.template_id)
                });
                if let Some(lease) = instance.lease.take() {
                    retired.push((
                        lease,
                        if !fatal && played_out {
                            SessionEnd::Finished
                        } else {
                            SessionEnd::Aborted
                        },
                    ));
                }
            }
        }
        for (lease, end) in retired {
            if let TreeOwnerCloseStatus::Retired(Err(error)) = lease.close(end) {
                tracing::warn!(error = %error, "stopped profiling tree owner retirement failed");
            }
        }
    }

    /// Observe one initial idle root at its lane boundary, after that lane's
    /// last member is armed and before the next yield or lane begins.
    pub fn observe_initial_idle_root(self: &Rc<Self>, root_id: &str) {
        if self.cfg.gate_active
            && !self.runtime.has_fatal_error()
            && self.runtime.can_send_child_turn()
            && self.gate.borrow().root_in_flight(root_id).is_some()
        {
            self.gate.borrow_mut().observe_idle_root(root_id);
            self.arm_idle_watchdog(root_id);
        }
    }

    /// Latch the profiling frontier as armed (the arming loop completed).
    pub fn mark_frontier_armed(&self) {
        self.frontier_armed.set(true);
    }

    /// Whether the initial profiling arming loop has completed.
    pub fn frontier_armed(&self) -> bool {
        self.frontier_armed.get()
    }

    /// Close callback eligibility only after this driver's phase work has settled.
    ///
    /// A loop phase that ends before every lane replayed past its slice says
    /// so once (oracle `finalize_phase`): its results do not cover the loop.
    pub fn complete_phase(&self) {
        if self.phase_complete.replace(true) {
            return;
        }
        self.defer_queued_pressure();
        if let Some(slices) = &self.loop_slices {
            let unfinished = slices.in_slice.borrow().len();
            if unfinished > 0 {
                tracing::warn!(
                    unfinished,
                    total = slices.total,
                    "Loop: stopped with {unfinished} of {} slices unfinished, so these results do not cover the whole loop.",
                    slices.total
                );
            }
        }
    }

    /// Whether every loop lane has replayed past its slice and issuance
    /// stopped (oracle `lifecycle.loop_finished`). False outside a loop phase.
    #[cfg(test)]
    pub fn is_loop_finished(&self) -> bool {
        self.loop_slices
            .as_ref()
            .is_some_and(|slices| slices.in_slice.borrow().is_empty())
    }

    /// Mark a profiling turn of a loop phase as measured by its lane's slice
    /// or sent only for load (oracle `_mark_outside_slice`). Subagent turns
    /// belong to their tree's lane. A turn with no recorded timestamp has no
    /// place on the loop and is never measured.
    fn stamp_loop_slice(
        &self,
        book: &InstanceBook,
        shape: &TreeShape,
        lane: usize,
        turn: &mut TurnToSend,
    ) {
        let Some(slices) = &self.loop_slices else {
            return;
        };
        let Some(layout) = self.plan.loop_layout.as_ref() else {
            return;
        };
        let place = book.loop_cursor(lane, layout).zip(
            shape
                .timestamp_ms(&turn.conversation_id, turn.turn_index)
                .filter(|timestamp| timestamp.is_finite()),
        );
        let Some((cursor, timestamp_ms)) = place else {
            if slices
                .unplaced_warned
                .borrow_mut()
                .insert((turn.conversation_id.to_string(), turn.turn_index))
            {
                tracing::warn!(
                    conversation = %turn.conversation_id,
                    turn_index = turn.turn_index,
                    "No loop place for {:?}; not measuring it.",
                    turn.conversation_id
                );
            }
            turn.outside_slice = true;
            return;
        };
        match u32::try_from(lane) {
            Ok(slice_lane) if layout.in_slice(&cursor, timestamp_ms) => {
                turn.slice_lane = Some(slice_lane);
                if let Some(count) = slices.measured.borrow_mut().get_mut(lane) {
                    *count += 1;
                }
            }
            _ => turn.outside_slice = true,
        }
    }

    /// On every profiling return of a loop phase, retire the lane once the
    /// returned turn lies past its slice; when the last lane retires, end
    /// issuance of roots and children alike (oracle
    /// `_finish_lane_past_its_slice`, `finish_loop`, `signal_sending_complete`).
    /// In-flight requests then drain with no grace deadline, and paused
    /// branches are never resumed: nothing after the loop is measured.
    fn observe_loop_return(
        &self,
        lane: usize,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
    ) {
        let Some(slices) = &self.loop_slices else {
            return;
        };
        let Some(layout) = self.plan.loop_layout.as_ref() else {
            return;
        };
        if !slices.in_slice.borrow().contains(&lane) {
            return;
        }
        let is_past = {
            let book = self.book.borrow();
            let timestamp_ms = book
                .lanes
                .get(lane)
                .and_then(Option::as_ref)
                .and_then(|instance| {
                    self.shapes[instance.shape_index]
                        .timestamp_ms(&credit.conversation_id, credit.turn_index)
                });
            book.loop_cursor(lane, layout)
                .zip(timestamp_ms)
                .is_some_and(|(cursor, timestamp_ms)| layout.past_slice(&cursor, timestamp_ms))
        };
        if !is_past {
            return;
        }
        let left = {
            let mut in_slice = slices.in_slice.borrow_mut();
            in_slice.remove(&lane);
            in_slice.len()
        };
        // Native-only diagnostic; the oracle retires the lane the same way
        // without saying so. A lane can pass its slice unmeasured, for
        // example when it lapped the loop under warmup pressure.
        if slices
            .measured
            .borrow()
            .get(lane)
            .is_some_and(|count| *count == 0)
        {
            tracing::warn!(
                lane,
                "Loop: lane {lane} passed its slice without sending a measured request, so its \
                 slice of the loop is not in these results."
            );
        }
        tracing::info!(
            lane,
            left,
            "Loop: lane {lane} passed its slice, {left} left"
        );
        if left == 0 {
            self.runtime.finish_issuance();
        }
    }

    /// Final phase completion: release parked member timers, settle the
    /// cutoff, and retire members still pinned Live by an unfired timer.
    ///
    /// A recorded delay that saturates the virtual clock (e.g. a think_time
    /// of 1e10 s overflowing i64 ns) parks its member's next-turn timer where
    /// it cannot fire within the run; after `wait_idle` drains all dispatched
    /// work, that member would otherwise stay Live forever and its session
    /// would pin the run open at shutdown. `settle_cutoff` alone does not
    /// cover this: it only retires members whose dispatch was attempted
    /// (`pending_dispatch`), and skips the root. Mid-grace cutoff settlement
    /// (`on_sending_complete`) must keep using `settle_cutoff` directly:
    /// parked timers there legitimately fire during the drain.
    ///
    /// Terminal settlement admits no new work: joins are marked elapsed but
    /// never released here — a truncated child's parent issuing past the
    /// drain barrier would contradict the cutoff. Oracle accounting note:
    /// an unissued-at-cleanup join is not a suppression event (suppression
    /// counts only a gate refusal of an actually-released join).
    pub fn finalize_cutoff(self: &Rc<Self>) {
        if self.phase_complete.get() || self.runtime.has_fatal_error() {
            return;
        }
        // Parked timer tasks observe the cancel epoch and exit without
        // dispatching; after `wait_idle` no legitimate dispatch is pending.
        self.runtime.scheduler().cancel_pending();
        self.settle_cutoff_inner(false);
        let mut book = self.book.borrow_mut();
        for instance in book.lanes.iter_mut().flatten() {
            let mut stuck = Vec::new();
            for member in &instance.members {
                if member.state == MemberState::Live {
                    stuck.push(member.occurrence);
                }
            }
            for occurrence in stuck {
                let member = &instance.members[occurrence];
                let child = (occurrence != 0 && instance.counts_child_stop(occurrence))
                    .then_some((member.origin, member.first_disposition));
                instance.mark_terminal(occurrence);
                if let Some((origin, disposition)) = child {
                    self.ledger
                        .borrow_mut()
                        .child_truncated(origin, disposition);
                }
            }
        }
    }

    /// Profiling cleanup follows canceled dispatches, expired joins, then
    /// gate-retained refusals. Warmup never calls this: its frontier is handed off.
    pub fn settle_cutoff(self: &Rc<Self>) {
        self.settle_cutoff_inner(true);
    }

    fn settle_cutoff_inner(self: &Rc<Self>, release_joins: bool) {
        if self.phase_complete.get() || self.runtime.has_fatal_error() {
            // Fatal/Unknown evidence must not become synthetic branch events.
            // Phase-owned failure cleanup only retires/cancels real authority.
            return;
        }
        let mut canceled = Vec::new();
        {
            let mut book = self.book.borrow_mut();
            for (lane, instance) in book.lanes.iter_mut().enumerate() {
                let Some(instance) = instance else { continue };
                // Called after scheduler wait_idle: canceled timer futures no
                // longer own work, even though their normal epilogues did not run.
                instance.armed_timers = 0;
                let pending: Vec<usize> = instance
                    .members
                    .iter()
                    .filter(|member| {
                        member.occurrence != 0
                            && member.state == MemberState::Live
                            && member.pending_dispatch
                    })
                    .map(|member| member.occurrence)
                    .collect();
                for occurrence in pending {
                    let counts = instance.counts_child_stop(occurrence);
                    let member = &mut instance.members[occurrence];
                    member.pending_dispatch = false;
                    member.state = MemberState::Terminal;
                    canceled.push((
                        lane,
                        occurrence,
                        counts.then_some((member.origin, member.first_disposition)),
                    ));
                }
            }
        }
        for (lane, occurrence, child) in canceled {
            if let Some((origin, disposition)) = child {
                self.ledger
                    .borrow_mut()
                    .child_truncated(origin, disposition);
            }
            if release_joins {
                self.after_member_terminal(lane, occurrence);
            }
        }
        let lanes = self.book.borrow().lanes.len();
        for lane in 0..lanes {
            if let Some(instance) = self
                .book
                .borrow_mut()
                .lanes
                .get_mut(lane)
                .and_then(Option::as_mut)
            {
                for join in &instance.parked_joins {
                    join.deadline_elapsed.set(true);
                }
            }
            // Terminal settlement (finalize_cutoff) marks joins elapsed but
            // must not release them: a released parent would issue past the
            // drain barrier.
            if release_joins {
                self.release_ready_joins(lane);
            }
        }
        // A canceled gate-retained dispatch invokes the same stop callback as a
        // later wire refusal. New join releases can themselves be gate-retained.
        loop {
            let mut retained: Vec<_> = self
                .parked
                .borrow_mut()
                .drain()
                .map(|(_, parked)| parked)
                .collect();
            if retained.is_empty() {
                break;
            }
            retained
                .sort_by_key(|parked| (parked.lane, parked.occurrence, parked.turn.turn_index()));
            for parked in retained {
                let child = {
                    let mut book = self.book.borrow_mut();
                    let Some(instance) = book.lanes.get_mut(parked.lane).and_then(Option::as_mut)
                    else {
                        continue;
                    };
                    instance.gate_pending = instance.gate_pending.saturating_sub(1);
                    if parked.kind == DispatchKind::Join {
                        // Gate cancellation likewise has no child-refusal hook
                        // for joins; do not publish a false child completion.
                        continue;
                    }
                    let member = &instance.members[parked.occurrence];
                    let child = (parked.kind == DispatchKind::Member
                        && parked.occurrence != 0
                        && member.state == MemberState::Live
                        && instance.counts_child_stop(parked.occurrence))
                    .then_some((member.origin, member.first_disposition));
                    instance.mark_terminal(parked.occurrence);
                    child
                };
                if let Some((origin, disposition)) = child {
                    self.ledger
                        .borrow_mut()
                        .child_truncated(origin, disposition);
                }
                if release_joins {
                    self.after_member_terminal(parked.lane, parked.occurrence);
                }
            }
        }
    }

    /// Arm the per-tree idle-gap-cap watchdog when `root_id` is idle with no
    /// watchdog outstanding. Reissuing or closing the root cancels its physical
    /// sleep; the gate generation remains the stale-callback backstop.
    pub fn arm_idle_watchdog(self: &Rc<Self>, root_id: &str) {
        let (delay_ns, delay_s, generation, in_flight) = {
            let mut gate = self.gate.borrow_mut();
            if !gate.needs_idle_watchdog_arm(root_id) {
                let already_armed =
                    gate.root_in_flight(root_id) == Some(0) && gate.idle_watchdog_is_armed(root_id);
                drop(gate);
                if already_armed {
                    emit_trace_idle_watchdog!(root_id, TraceIdleWatchdogDecision::AlreadyArmed);
                }
                return;
            }
            let Some(cap_seconds) = gate.root_idle_gap_cap_seconds() else {
                return;
            };
            if cap_seconds < 0.0 {
                return;
            }
            let expired = gate.root_idle_cap_expired(root_id);
            let delay_ns = if expired {
                0
            } else {
                (cap_seconds * 1_000_000_000.0) as i64
            };
            let delay_s = if expired { 0.0 } else { cap_seconds };
            let in_flight = gate.root_in_flight(root_id).unwrap_or(0);
            (
                delay_ns,
                delay_s,
                gate.mark_idle_watchdog_armed(root_id),
                in_flight,
            )
        };
        let target_ns = self.runtime.now_ns().saturating_add(delay_ns);
        let root = root_id.to_string();
        let driver = Rc::downgrade(self);
        let handle = self.runtime.scheduler().schedule_observer_at_ns(
            target_ns,
            Box::pin(async move {
                let Some(driver) = driver.upgrade() else {
                    return;
                };
                driver.idle_watchdogs.borrow_mut().remove(&root);
                if !driver
                    .gate
                    .borrow_mut()
                    .fire_idle_watchdog(&root, generation)
                {
                    return;
                }
                driver.enforce_idle_cap(&root);
            }),
        );
        let previous = self
            .idle_watchdogs
            .borrow_mut()
            .insert(root_id.to_string(), handle);
        if let Some(previous) = previous {
            previous.abort();
        }
        emit_trace_idle_watchdog!(
            root_id,
            TraceIdleWatchdogDecision::Armed { delay_s, in_flight },
        );
    }

    /// Enforce an already-fired cap directly. The watchdog caller has consumed
    /// its generation; the grouped-completion caller arrives here only when no
    /// watchdog is outstanding. Neither path arms another timer.
    fn enforce_idle_cap(self: &Rc<Self>, root_id: &str) {
        let Some(in_flight) = self.gate.borrow().root_in_flight(root_id) else {
            return;
        };
        if in_flight != 0 {
            emit_trace_idle_watchdog!(root_id, TraceIdleWatchdogDecision::FiredBusy { in_flight });
            return;
        }
        self.gate.borrow_mut().mark_idle_cap_expired(root_id);
        let running_group_tasks = self.runtime.scheduler().running_count_for_group(root_id);
        if running_group_tasks > 0 {
            // The activated timer has not settled its issue decision. Its
            // completion observer re-enters this path after the running-group
            // and drain guards release, so deferral cannot strand the cap.
            emit_trace_idle_watchdog!(
                root_id,
                TraceIdleWatchdogDecision::Deferred {
                    running_group_tasks,
                },
            );
            return;
        }
        let shifted = self
            .runtime
            .scheduler()
            .cap_pending_delay_for_group(root_id, 0);
        if shifted <= 0 {
            let pending_timers = self.runtime.scheduler().pending_count_for_group(root_id);
            emit_trace_idle_watchdog!(
                root_id,
                TraceIdleWatchdogDecision::FiredNoAdvance { pending_timers },
            );
            return;
        }
        aiperf_core::oracle_log!(
            aiperf_core::model::report::oracle_log::phase::PerTraceIdleCapAdvanced {
                root: root_id,
                shifted_s: shifted as f64 / crate::phase_decision::agentic_replay::NS_PER_SECOND,
            }
        );
    }

    fn on_grouped_timer_done(self: &Rc<Self>, root_id: &str) {
        if !self.cfg.gate_active || !self.gate.borrow().needs_idle_cap_enforcement(root_id) {
            return;
        }
        emit_trace_idle_watchdog!(root_id, TraceIdleWatchdogDecision::ReapplyExpiredCap);
        self.enforce_idle_cap(root_id);
    }

    fn cancel_idle_watchdog(&self, root_id: &str) -> bool {
        let handle = self.idle_watchdogs.borrow_mut().remove(root_id);
        if let Some(handle) = handle {
            handle.abort();
            true
        } else {
            false
        }
    }

    fn observe_root_issued(&self, root_id: &str, conversation_id: Option<&str>, turn_index: i64) {
        self.gate.borrow_mut().observe_issued(root_id);
        if self.cancel_idle_watchdog(root_id)
            && let Some(conversation_id) = conversation_id
        {
            let in_flight = self.gate.borrow().root_in_flight(root_id).unwrap_or(0);
            emit_trace_idle_watchdog!(
                root_id,
                TraceIdleWatchdogDecision::CancelledByIssue {
                    conversation_id,
                    turn_index,
                    in_flight,
                },
            );
        }
    }

    fn close_root(&self, root_id: &str) {
        self.gate.borrow_mut().close_root(root_id);
        self.cancel_idle_watchdog(root_id);
    }

    /// Timer groups for an instance dispatch: the tree's root group (so the
    /// per-tree idle watchdog can pull the timer forward) plus the phase-wide
    /// system-idle group when configured.
    fn timer_groups(&self, root_id: &str) -> Vec<String> {
        let mut groups = Vec::new();
        if self.cfg.gate_active {
            groups.push(root_id.to_string());
        }
        if self.system_idle.is_some() {
            groups.push(SYSTEM_IDLE_GROUP.to_string());
        }
        groups
    }

    /// Arm a dispatch/deadline timer for an instance, tracking it for drain
    /// accounting.
    fn arm_timer(self: &Rc<Self>, lane: usize, target_ns: i64, task: LocalTask) {
        self.arm_timer_inner(lane, target_ns, task, true);
    }

    /// Arm a dispatch timer at an unfireable target (a recorded delay that
    /// saturates the i64 virtual clock, e.g. an uncapped think_time of
    /// 1e10 s) WITHOUT holding the phase's drain barrier: the timer parks as
    /// an observer so `wait_idle` drains with the member parked, and
    /// `finalize_cutoff` retires the still-Live member at the phase cutoff.
    /// Callers must first prove no idle cap covers the lane
    /// (`dispatch_is_cap_recoverable`): a configured per-tree or system idle
    /// cap retargets grouped timers at cap expiry, which a group-less observer
    /// would bypass.
    fn arm_uncounted_timer(self: &Rc<Self>, lane: usize, target_ns: i64, task: LocalTask) {
        self.arm_timer_inner(lane, target_ns, task, false);
    }

    fn arm_timer_inner(
        self: &Rc<Self>,
        lane: usize,
        target_ns: i64,
        task: LocalTask,
        counted: bool,
    ) {
        {
            let mut book = self.book.borrow_mut();
            let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
                return;
            };
            instance.armed_timers += 1;
        }
        let book = self.book.clone();
        let wrapped: LocalTask = Box::pin(async move {
            task.await;
            if let Some(instance) = book
                .borrow_mut()
                .lanes
                .get_mut(lane)
                .and_then(Option::as_mut)
            {
                instance.armed_timers = instance.armed_timers.saturating_sub(1);
            }
        });
        let scheduler = self.runtime.scheduler();
        if !counted {
            scheduler.schedule_observer_at_ns(target_ns, wrapped);
            return;
        }
        let groups = {
            let book = self.book.borrow();
            match book.lanes.get(lane).and_then(Option::as_ref) {
                Some(instance) => self.timer_groups(&instance.root_id()),
                None => Vec::new(),
            }
        };
        if groups.is_empty() {
            scheduler.schedule_at_ns(target_ns, wrapped);
        } else {
            scheduler.schedule_grouped_at_ns(target_ns, &groups, wrapped);
        }
    }

    /// Ensure the member's phase-local native session exists with the
    /// instance's marker scalar bound BEFORE any body is built, so no body
    /// needs a post-hoc marker rewrite. One session per realized member per
    /// phase; identical rebinds are preserved, changed ones rejected by the
    /// backend.
    fn ensure_session(&self, lane: usize, occurrence: usize) -> Option<()> {
        let source = self.source.borrow();
        let mut book = self.book.borrow_mut();
        let instance = book.lanes.get_mut(lane)?.as_mut()?;
        let marker_hex = instance.marker_hex.clone();
        let member = instance.members.get_mut(occurrence)?;
        if member.session.is_some() {
            return Some(());
        }
        let session_id = member.session_id.clone()?;
        let session = match source.session_for(&member.template_id, session_id) {
            Ok(session) => session,
            Err(error) => {
                tracing::warn!(error = %error, template = %member.template_id, "agentic session mint failed");
                return None;
            }
        };
        if let Some(hex) = marker_hex {
            let key = match crate::dataset::program_bindings::session_value_key(0) {
                Ok(key) => key,
                Err(error) => {
                    tracing::warn!(error = %error, "cache-bust session key failed");
                    return None;
                }
            };
            match session.bind_session_value(key, hex.as_bytes()) {
                Ok(aiperf_core::dispatch::turn::SessionValueBinding::Bound)
                | Ok(aiperf_core::dispatch::turn::SessionValueBinding::Unused) => {}
                Ok(aiperf_core::dispatch::turn::SessionValueBinding::Unsupported) => {
                    tracing::warn!(
                        template = %member.template_id,
                        "session backend cannot bind the cache-bust marker scalar"
                    );
                    return None;
                }
                Err(error) => {
                    tracing::warn!(error = %error, "cache-bust marker bind failed");
                    return None;
                }
            }
        }
        member.session = Some(session);
        Some(())
    }

    fn identity_build_options(
        &self,
        lane: usize,
        occurrence: usize,
        position: usize,
    ) -> Option<aiperf_core::dispatch::turn::TurnBuildOptions<'static>> {
        let result =
            (|| -> Result<uuid::Uuid, crate::scheduling::agentic_tree::AgenticTreeError> {
                let book = self.book.borrow();
                let instance =
                    book.lanes.get(lane).and_then(Option::as_ref).ok_or(
                        crate::scheduling::agentic_tree::AgenticTreeError::InvalidTopology,
                    )?;
                let member = instance
                    .members
                    .get(occurrence)
                    .ok_or(crate::scheduling::agentic_tree::AgenticTreeError::InvalidTopology)?;
                let identity = &instance.identity;
                let phase = self
                    .request_identity_phases
                    .get(&identity.phase)
                    .ok_or(crate::scheduling::agentic_tree::AgenticTreeError::InvalidTopology)?;
                let mut coordinate = super::instance::session_coordinate(
                    identity,
                    lane,
                    instance.lane_generation,
                    &member.template_id,
                    occurrence,
                )?;
                coordinate.phase = phase;
                coordinate.session_position = position as u64;
                let id = identity.mint.borrow_mut().mint(
                    aiperf_core::dispatch::identity::IdentityKind::Request,
                    coordinate,
                )?;
                Ok(id)
            })();
        match result {
            Ok(id) => Some(aiperf_core::dispatch::turn::TurnBuildOptions {
                request_id: Some(id),
                ..self.cfg.build_options
            }),
            Err(error) => {
                self.runtime.record_fatal_error(anyhow::anyhow!(error));
                None
            }
        }
    }

    /// Stamp the instance DAG identity onto a freshly built turn: static depth,
    /// the parent occurrence's live session id, and the tree root's own UUID
    /// (the oracle stamps the root's runtime id, never a template id and never
    /// None-means-self externally).
    fn stamp_identity(&self, lane: usize, occurrence: usize, turn: &mut TurnToSend) {
        let book = self.book.borrow();
        let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
            return;
        };
        let shape = &self.shapes[instance.shape_index];
        let member = &shape.members[occurrence];
        turn.agent_depth = member.depth;
        turn.is_spawn = member
            .incoming_branch
            .is_some_and(|branch| !shape.branches[branch].spec.mode_fork);
        turn.parent_correlation_id = member
            .parent_occurrence
            .and_then(|parent| instance.members[parent].session_id.clone());
        turn.root_correlation_id = Some(instance.root_id().to_string());
        // Cache-bust provenance for the raw export (oracle `Credit`
        // `cache_bust_marker`/`cache_bust_target`): the tree's minted marker
        // text applies to every turn of the tree — the marked first message
        // persists in full-history dispatch — and the target accompanies it
        // exactly when a marker was minted (absent, never null, otherwise).
        // Warmup-isolation markers are compiled into warmup content only, so
        // they are not stamped onto profiling turns.
        turn.cache_bust_marker = instance.marker_text.clone().filter(|_| {
            !matches!(
                book.cache_bust_target,
                aiperf_core::model::exchange::cache_bust::CacheBustTarget::WarmupIsolationSystem
                    | aiperf_core::model::exchange::cache_bust::CacheBustTarget::WarmupIsolationFirstTurn
            ) || self.cfg.phase == AgenticPhase::Warmup
        });
        turn.cache_bust_target = turn
            .cache_bust_marker
            .is_some()
            .then(|| book.cache_bust_target.as_snake_str().to_string());
        self.stamp_loop_slice(&book, shape, lane, turn);
    }

    /// Build the member's next turn at its ORIGINAL cursor with the phase
    /// build options (scalar binding precedes body emission).
    fn build_next(&self, lane: usize, occurrence: usize) -> Option<TurnToSend> {
        self.ensure_session(lane, occurrence)?;
        let options = self.identity_build_options(
            lane,
            occurrence,
            self.book
                .borrow()
                .lanes
                .get(lane)?
                .as_ref()?
                .members
                .get(occurrence)?
                .next_index,
        )?;
        let book = self.book.borrow();
        let instance = book.lanes.get(lane)?.as_ref()?;
        let member = instance.members.get(occurrence)?;
        let session = member.session.as_ref()?;
        match session.build_turn_at(member.next_index, None, options) {
            Ok(mut turn) => {
                drop(book);
                if let Some(instance) = self
                    .book
                    .borrow_mut()
                    .lanes
                    .get_mut(lane)
                    .and_then(Option::as_mut)
                {
                    instance.members[occurrence].built_any = true;
                }
                if let Some(id) = options.request_id {
                    turn.uuid = id;
                }
                self.stamp_identity(lane, occurrence, &mut turn);
                Some(turn)
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    template = %member.template_id,
                    index = member.next_index,
                    "agentic turn build failed"
                );
                None
            }
        }
    }

    /// Schedule a member's next turn at `target_ns`: build it, then either park
    /// it behind its join gate (deadline AND children) or arm its dispatch
    /// timer.
    pub fn schedule_member(self: &Rc<Self>, lane: usize, occurrence: usize, target_ns: i64) {
        self.schedule_member_inner(lane, occurrence, target_ns, false);
    }

    /// A return-fired child whose recorded offset already elapsed: dispatch
    /// through a ready task, not an elapsed timer (see
    /// `fire_branches_at_return`). Returns whether the child reached a
    /// post-mint dispatch trial (dispatched or join-parked); a pre-mint
    /// session failure returns false so the parent's own continuation is not
    /// deferred behind a child that never entered the dispatch batch (oracle:
    /// a failed `start_branch_child` is never appended to the gather, and an
    /// empty gather does not yield).
    fn schedule_fired_child(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        target_ns: i64,
    ) -> bool {
        self.schedule_member_inner(lane, occurrence, target_ns, true)
    }

    /// Register every initial member's cutoff custody before enrollment can yield.
    pub(super) fn prepare_initial_profiling_member(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        target_ns: i64,
        due_at_anchor: bool,
    ) -> Option<PreparedInitialMember> {
        let (root_uuid, root_id, next_index, waiting_template) = {
            let book = self.book.borrow();
            let instance = book.lanes.get(lane)?.as_ref()?;
            let member = instance.members.get(occurrence)?;
            if member.state != MemberState::Live {
                return None;
            }
            (
                instance.root_uuid(),
                instance.root_id(),
                member.next_index,
                instance
                    .waiting_join(&self.shapes[instance.shape_index], occurrence)
                    .is_some()
                    .then(|| member.template_id.clone()),
            )
        };
        let join_deadline = if let Some(conversation_id) = waiting_template {
            let deadline = Rc::new(Cell::new(self.cfg.zero_idle));
            self.ledger
                .borrow_mut()
                .parent_suspended(root_uuid, occurrence, next_index);
            self.book.borrow_mut().lanes[lane]
                .as_mut()?
                .parked_joins
                .push(super::instance::ParkedJoin {
                    member: occurrence,
                    turn: ParkedTurn::Unbuilt {
                        conversation_id,
                        turn_index: next_index,
                    },
                    target_ns,
                    deadline_elapsed: deadline.clone(),
                });
            Some(deadline)
        } else {
            self.book.borrow_mut().lanes[lane].as_mut()?.members[occurrence].pending_dispatch =
                true;
            None
        };
        Some(PreparedInitialMember {
            lane,
            occurrence,
            root_uuid,
            root_id,
            next_index,
            target_ns,
            due_at_anchor,
            join_deadline,
        })
    }

    /// Arm prepared custody without recomputing a join after callbacks can run.
    pub(super) fn arm_initial_profiling_member(self: &Rc<Self>, prepared: PreparedInitialMember) {
        if self.phase_complete.get()
            || self.draining.get()
            || self.runtime.has_fatal_error()
            || !self.runtime.can_send_child_turn()
        {
            return;
        }
        let PreparedInitialMember {
            lane,
            occurrence,
            root_uuid,
            root_id,
            next_index,
            target_ns,
            due_at_anchor,
            join_deadline,
        } = prepared;
        {
            let book = self.book.borrow();
            let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                return;
            };
            let Some(member) = instance.members.get(occurrence) else {
                return;
            };
            if instance.root_uuid() != root_uuid
                || member.state != MemberState::Live
                || member.next_index != next_index
            {
                return;
            }
            let has_custody = match &join_deadline {
                Some(deadline) => instance.parked_joins.iter().any(|parked| {
                    parked.member == occurrence
                        && parked.turn.turn_index() == next_index
                        && Rc::ptr_eq(&parked.deadline_elapsed, deadline)
                }),
                None => member.pending_dispatch,
            };
            if !has_custody {
                return;
            }
        }
        if join_deadline.is_none() && due_at_anchor {
            // The oracle issues a zero-at-anchor initial member inline, before
            // observe_idle_root. Do not schedule a timer and then manufacture
            // an armed/cancelled watchdog pair by observing before it polls.
            self.clear_pending_dispatch(lane, occurrence);
            let Some(turn) = self.build_next(lane, occurrence) else {
                self.settle_build_failure(lane, occurrence);
                return;
            };
            self.submit_or_issue(
                lane,
                occurrence,
                ParkedTurn::Built(turn),
                target_ns,
                DispatchKind::Member,
            );
            return;
        }
        if let Some(deadline_elapsed) = join_deadline {
            if self.cfg.zero_idle {
                self.release_ready_joins(lane);
                return;
            }
            self.arm_join_deadline(lane, occurrence, root_uuid, target_ns, deadline_elapsed);
            return;
        }
        if let Some(instance) = self
            .book
            .borrow_mut()
            .lanes
            .get_mut(lane)
            .and_then(Option::as_mut)
        {
            instance.armed_timers += 1;
        } else {
            return;
        }
        let this = self.clone();
        let task: LocalTask = Box::pin(async move {
            {
                let mut book = this.book.borrow_mut();
                let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
                    return;
                };
                if instance.root_uuid() != root_uuid {
                    return;
                }
                // Release this timer's drain hold before synchronous build or
                // refusal cleanup can decide whether the lane should recycle.
                instance.armed_timers = instance.armed_timers.saturating_sub(1);
                let Some(member) = instance.members.get_mut(occurrence) else {
                    return;
                };
                if member.state != MemberState::Live || member.next_index != next_index {
                    return;
                }
            }
            if this.phase_complete.get() || this.draining.get() || this.runtime.has_fatal_error() {
                return;
            }
            if !this.runtime.can_send_child_turn() {
                // Keep pending custody until the existing phase-cutoff path
                // classifies unbuilt children and cancels ready peer timers.
                this.retire_stopped_owners();
                return;
            }
            this.clear_pending_dispatch(lane, occurrence);
            let Some(turn) = this.build_next(lane, occurrence) else {
                this.settle_build_failure(lane, occurrence);
                return;
            };
            this.submit_or_issue(
                lane,
                occurrence,
                ParkedTurn::Built(turn),
                target_ns,
                DispatchKind::Member,
            );
        });
        let groups = self.timer_groups(&root_id);
        let scheduler = self.runtime.scheduler();
        if groups.is_empty() {
            scheduler.schedule_at_ns(target_ns, task);
        } else {
            scheduler.schedule_grouped_at_ns(target_ns, &groups, task);
        }
    }

    fn schedule_member_inner(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        target_ns: i64,
        ready_task: bool,
    ) -> bool {
        let Some(turn) = self.build_next(lane, occurrence) else {
            let (minted, final_parent) = {
                let book = self.book.borrow();
                let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                    return false;
                };
                let shape = &self.shapes[instance.shape_index];
                let final_parent =
                    shape.members[occurrence]
                        .parent_occurrence
                        .is_some_and(|parent| {
                            let member = &instance.members[parent];
                            member.next_index >= shape.turn_count(&member.template_id)
                        });
                (instance.members[occurrence].session.is_some(), final_parent)
            };
            if ready_task && minted && final_parent {
                // A final spawning parent has no continuation to defer behind
                // the child gather. Keep this failed child live until the ready
                // rollback so its lane cannot recycle before ready peers.
                // Warmup drain cancels timers, not this task; a global abort
                // discards the phase before it can publish a handoff.
                let this = self.clone();
                self.runtime.scheduler().execute_async(Box::pin(async move {
                    this.settle_build_failure(lane, occurrence);
                }));
            } else {
                self.settle_build_failure(lane, occurrence);
            }
            return minted;
        };
        let waiting = {
            let book = self.book.borrow();
            let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                return false;
            };
            let shape = &self.shapes[instance.shape_index];
            instance
                .waiting_join(shape, occurrence)
                .map(|join| join.turn_index)
        };
        if let Some(_join_turn) = waiting {
            self.park_join(lane, occurrence, ParkedTurn::Built(turn), target_ns);
            return true;
        }
        if !ready_task {
            self.schedule_dispatch(
                lane,
                occurrence,
                turn,
                target_ns,
                DispatchScheduling::QuotaPressureReady,
            );
            return true;
        }
        // Ready task without the elapsed-timer yield: the dispatch polls in
        // spawn order after this callback batch, so a peer lane's later-queued
        // drain recycle observes the budget this admission closes (oracle
        // gather ordering). Deliberately not a group timer: an already-ready
        // dispatch has no future target for cancel_pending or
        // cap_pending_delay_for_group to act on. It is a counted task under
        // the scheduler's global abort-epoch guard and keeps the timer path's
        // pending_dispatch bookkeeping for cutoff settlement.
        {
            let mut book = self.book.borrow_mut();
            if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                instance.members[occurrence].pending_dispatch = true;
            }
        }
        let this = self.clone();
        self.runtime.scheduler().execute_async(Box::pin(async move {
            this.clear_pending_dispatch(lane, occurrence);
            this.submit_or_issue(
                lane,
                occurrence,
                ParkedTurn::Built(turn),
                target_ns,
                DispatchKind::Member,
            );
        }));
        true
    }

    fn settle_build_failure(self: &Rc<Self>, lane: usize, occurrence: usize) {
        let mut book = self.book.borrow_mut();
        let mut build_outcome = None;
        if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
            let member = &instance.members[occurrence];
            build_outcome = Some((occurrence != 0, member.origin, member.built_any));
            let never_built = !member.built_any;
            instance.mark_terminal(occurrence);
            // No credit or pending turn exists for a never-built member.
            // A mid-stream failure retains its returned handoff frontier.
            if never_built {
                instance.members[occurrence].session_id = None;
            }
        }
        drop(book);
        match build_outcome {
            Some((_, RegistrationOrigin::Seeded, false)) => {
                self.runtime.record_fatal_error(anyhow::anyhow!(
                    "agentic build failed for a seeded member"
                ));
            }
            Some((true, RegistrationOrigin::Fired, false)) => {
                self.ledger.borrow_mut().child_registration_failed();
            }
            Some((_, _, true)) | Some((false, RegistrationOrigin::Fired, false)) | None => {}
        }
        self.after_member_terminal(lane, occurrence);
    }

    /// Park a join-gated parent turn: release requires the recorded replay
    /// deadline AND every required child terminal. Under zero-idle pressure the
    /// deadline is immediately elapsed — the children are still mandatory.
    fn park_join(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: ParkedTurn,
        target_ns: i64,
    ) {
        let deadline_elapsed = Rc::new(Cell::new(self.cfg.zero_idle));
        // A parent pausing on a live join counts once per (lane, occurrence,
        // turn); a seeded-waiting parent was already counted at registration.
        let root_uuid = match self.book.borrow().lanes.get(lane).and_then(Option::as_ref) {
            Some(instance) => instance.root_uuid(),
            None => return,
        };
        self.ledger
            .borrow_mut()
            .parent_suspended(root_uuid, occurrence, turn.turn_index());
        let unsatisfiable = {
            let mut book = self.book.borrow_mut();
            let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
                return;
            };
            let shape = &self.shapes[instance.shape_index];
            if instance.fail_fast_gate_unsatisfiable(shape, occurrence, turn.turn_index()) {
                // The oracle's rebuilt join can never release (see
                // `TreeInstance::fail_fast_gate_unsatisfiable`): the parent is
                // suspended and never issues this turn. Abandon it as the
                // cascade abandons a parked parent, so it stops holding the
                // tree open; its post-cascade children keep ordinary
                // accounting.
                instance.abandon_fail_fast_parent(occurrence);
                true
            } else {
                instance.parked_joins.push(super::instance::ParkedJoin {
                    member: occurrence,
                    turn,
                    target_ns,
                    deadline_elapsed: deadline_elapsed.clone(),
                });
                false
            }
        };
        if unsatisfiable {
            self.recheck_drain(lane);
            return;
        }
        if self.cfg.zero_idle {
            self.release_ready_joins(lane);
            return;
        }
        self.arm_join_deadline(lane, occurrence, root_uuid, target_ns, deadline_elapsed);
    }

    /// Arm the counted deadline timer of a parked join (`park_join` and a
    /// seeded-waiting initial profiling member share it). When it fires it
    /// marks the deadline elapsed and releases ready joins. A fail-fast
    /// cascade that abandoned the parent dropped its parked join while this
    /// deadline was armed, so the tree's last drain check saw this timer's
    /// count; re-check drain once the timer wrapper (`arm_timer_inner`)
    /// releases that count — a fresh ready task runs after this one completes.
    /// Without fail-fast no parent is ever abandoned and the tail is inert.
    fn arm_join_deadline(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        root_uuid: uuid::Uuid,
        target_ns: i64,
        deadline_elapsed: Rc<Cell<bool>>,
    ) {
        let this = self.clone();
        self.arm_timer(
            lane,
            target_ns,
            Box::pin(async move {
                deadline_elapsed.set(true);
                this.release_ready_joins(lane);
                let abandoned = this
                    .book
                    .borrow()
                    .lanes
                    .get(lane)
                    .and_then(Option::as_ref)
                    .is_some_and(|instance| {
                        instance.root_uuid() == root_uuid
                            && instance.is_fail_fast_abandoned(occurrence)
                    });
                if abandoned {
                    let again = this.clone();
                    this.runtime.scheduler().execute_async(Box::pin(async move {
                        again.recheck_drain(lane);
                    }));
                }
            }),
        );
    }

    /// Clear a member's pending-dispatch mark (its timer fired).
    fn clear_pending_dispatch(&self, lane: usize, occurrence: usize) {
        let mut book = self.book.borrow_mut();
        if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
            instance.members[occurrence].pending_dispatch = false;
        }
    }

    /// Release every parked join whose deadline elapsed AND whose required
    /// children are all terminal, dispatching at the release instant (the
    /// later of the two conditions by construction).
    fn release_ready_joins(self: &Rc<Self>, lane: usize) {
        loop {
            let ready = {
                let mut book = self.book.borrow_mut();
                let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
                    return;
                };
                let shape = &self.shapes[instance.shape_index];
                let mut index = 0;
                let mut ready = None;
                while index < instance.parked_joins.len() {
                    let parked = &instance.parked_joins[index];
                    let join_ready = shape
                        .joins
                        .iter()
                        .filter(|join| {
                            join.parent_occurrence == parked.member
                                && join.turn_index == parked.turn.turn_index()
                        })
                        .all(|join| instance.join_satisfied(join));
                    if parked.deadline_elapsed.get() && join_ready {
                        ready = Some(instance.parked_joins.remove(index));
                        break;
                    }
                    index += 1;
                }
                ready
            };
            let Some(parked) = ready else { return };
            if self.runtime.has_fatal_error() {
                // Phase stop cancels the deferred parent rather than letting an
                // elapsed deadline issue it; account the member terminally so
                // the tree can drain.
                let occurrence = parked.member;
                let mut book = self.book.borrow_mut();
                if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                    instance.mark_terminal(occurrence);
                }
                drop(book);
                self.after_member_terminal(lane, occurrence);
                continue;
            }
            let now = self.runtime.now_ns();
            // Oracle `_release_blocked_join`: resumed counts when the gate
            // ACCEPTS the released turn (retained or issued); only an
            // immediate refusal suppresses — never an unissued-at-cleanup.
            match self.submit_or_issue(lane, parked.member, parked.turn, now, DispatchKind::Join) {
                Some(true) => self.ledger.borrow_mut().join_resumed(),
                Some(false) => self.ledger.borrow_mut().join_suppressed(),
                None => {}
            }
        }
    }

    /// Submit through the caller's dispatch channel, retaining timed custody
    /// unless source-batch quota pressure is already ready.
    fn schedule_dispatch(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: TurnToSend,
        target_ns: i64,
        scheduling: DispatchScheduling,
    ) {
        #[cfg(test)]
        if self.cfg.phase == AgenticPhase::Warmup && !self.cfg.priming {
            super::phase::PRESSURE_ORDER_PROBE.with(|slot| {
                if let Some(probe) = slot.borrow_mut().as_mut() {
                    probe.submitted.push(super::phase::PressureProbeMember {
                        lane,
                        occurrence,
                        conversation_id: turn.conversation_id.clone(),
                        turn_index: turn.turn_index,
                        root_id: turn.root_correlation_id.clone().unwrap(),
                    });
                }
            });
        }
        // Both counted ready work and future timers retain pending-dispatch
        // custody until their callback runs or phase cutoff settles the member.
        {
            let mut book = self.book.borrow_mut();
            if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                instance.members[occurrence].pending_dispatch = true;
            }
        }
        let ready_quota_pressure = scheduling == DispatchScheduling::QuotaPressureReady
            && self.cfg.phase == AgenticPhase::Warmup
            && !self.cfg.priming
            && self.cfg.zero_idle
            && self.cfg.quota_per_lane.is_some()
            && target_ns <= self.runtime.now_ns();
        let this = self.clone();
        let dispatch = Box::pin(async move {
            this.clear_pending_dispatch(lane, occurrence);
            this.submit_or_issue(
                lane,
                occurrence,
                ParkedTurn::Built(turn),
                target_ns,
                DispatchKind::Member,
            );
        });
        if ready_quota_pressure {
            // Quota pressure submits ready members in source order. An elapsed
            // timer's yield_now enters Tokio's deferred-LIFO wake stack in a
            // live runtime, reversing a batch that the simulation pump keeps
            // FIFO. Counted ready tasks preserve the oracle's dispatch order
            // without changing the generic timer's one-yield contract.
            self.runtime.scheduler().execute_async(dispatch);
        } else if target_ns == i64::MAX && !self.dispatch_is_cap_recoverable(lane) {
            // A member dispatch deferred to the clock horizon with NO idle cap
            // in effect can never fire within the run: uncapped recorded
            // delays saturate i64 ns (the oracle's f64 seconds stay
            // representable, so its replay parks forever instead — an
            // uncapped huge think_time simply never terminates there). Park
            // it uncounted so the phase's drain barrier resolves once all
            // fireable work completes; `finalize_cutoff` retires the member
            // at the cutoff. Join-DEADLINE arms (`arm_timer` direct) keep
            // counted semantics: a suspended join's horizon deadline must
            // fire when the queue drains to release the parent.
            self.arm_uncounted_timer(lane, target_ns, dispatch);
        } else {
            self.arm_timer(lane, target_ns, dispatch);
        }
    }

    /// Whether a lane's parked dispatch timers stay reachable by an idle cap:
    /// the per-tree idle-gap watchdog retargets its root group at cap expiry,
    /// and the phase-wide system-idle observer retargets the shared group.
    /// Either makes a horizon-saturated target fireable, so the dispatch must
    /// keep its counted drain custody (the oracle executes the turn at cap
    /// expiry rather than truncating it). A cap whose own delay saturates the
    /// clock (e.g. 1e10 s) parks the watchdog at the horizon too — that is
    /// not recovery, so it does not count here.
    fn dispatch_is_cap_recoverable(&self, _lane: usize) -> bool {
        let reachable =
            |cap_seconds: f64| cap_seconds >= 0.0 && (cap_seconds * 1e9) < i64::MAX as f64;
        if let Some(observer) = &self.system_idle
            && reachable(observer.cap_ns() as f64 / 1e9)
        {
            return true;
        }
        self.cfg.gate_active
            && self
                .gate
                .borrow()
                .root_idle_gap_cap_seconds()
                .is_some_and(reachable)
    }

    /// Submit the turn to the instance's replay gate (profiling/pressure) or
    /// issue eagerly (baseline primers, matching the oracle's pre-activation
    /// path). Gate retention parks the full dispatch until its recorded
    /// predecessor frontier completes. Returns the disposition for join
    /// accounting: `Some(true)` when retained or issued non-final;
    /// `Some(false)` on refusal OR an issued final-credit join (the oracle's
    /// issuer return-value quirk). `None` means not submitted. Warmup draining
    /// still submits to the paused gate so retained joins keep their counters.
    fn submit_or_issue(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: ParkedTurn,
        scheduled_ns: i64,
        kind: DispatchKind,
    ) -> Option<bool> {
        if self.runtime.has_fatal_error() {
            return None;
        }
        if self.draining.get() {
            if self.cfg.phase != AgenticPhase::Warmup || !self.cfg.gate_active {
                return None;
            }
            // Warmup pauses releases, not submission. Retained joins still
            // count resumed and keep their logical frontier for handoff.
            self.gate.borrow_mut().pause_releases();
        }
        if !self.cfg.gate_active {
            return self.issue_parked(lane, occurrence, turn, scheduled_ns, kind);
        }
        let (root_uuid, root_id, key) = {
            let book = self.book.borrow();
            let instance = book.lanes.get(lane).and_then(Option::as_ref)?;
            (
                instance.root_uuid(),
                instance.root_id(),
                ReplayTurnKey {
                    conversation_id: turn.conversation_id().to_string(),
                    turn_index: turn.turn_index() as i64,
                },
            )
        };
        let before = self.gate.borrow().released().len();
        let submit = self
            .gate
            .borrow_mut()
            .submit(crate::agentx::replay_gate::ReplayTurn {
                root_id: root_id.to_string(),
                key: key.clone(),
            });
        if let Err(error) = submit {
            // The oracle raises on a duplicate retained dispatch:
            // fail the phase closed.
            self.runtime
                .record_fatal_error(anyhow::anyhow!("replay gate submit: {error:?}"));
            return None;
        }
        let released_now = self.gate.borrow().released().len() > before;
        if released_now {
            self.released_cursor
                .set(self.gate.borrow().released().len());
            self.issue_parked(lane, occurrence, turn, scheduled_ns, kind)
        } else {
            self.parked.borrow_mut().insert(
                (root_uuid, key),
                ParkedDispatch {
                    kind,
                    lane,
                    occurrence,
                    turn,
                    scheduled_ns,
                },
            );
            {
                let mut book = self.book.borrow_mut();
                if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                    instance.gate_pending += 1;
                    // Gate retention is acceptance for tracking (oracle
                    // 1035-1055): a later refusal truncates WITHOUT rolling
                    // the spawn back.
                    if instance.members[occurrence].first_disposition == FirstDisposition::Pending {
                        instance.members[occurrence].first_disposition = FirstDisposition::Deferred;
                    }
                }
            }
            // A cap-expired idle tree whose retained turn was not ready re-arms
            // its watchdog immediately (Python `submit`, lines 271-272).
            if self.gate.borrow().needs_idle_rearm(&root_id) {
                self.arm_idle_watchdog(&root_id);
            }
            Some(true)
        }
    }

    #[cfg(test)]
    fn record_gate_release(&self, event: GateReleaseEvent) {
        if let Some(probe) = self.gate_release_probe.borrow().as_ref() {
            probe.events.borrow_mut().push(event);
            probe.changed.notify_waiters();
        }
    }

    /// Drain the gate's released log after a completion and issue every parked
    /// turn it released (single-threaded: the delta belongs to `root_uuid`).
    fn drain_released(self: &Rc<Self>, root_uuid: uuid::Uuid) {
        let released = self.gate.borrow().released().len();
        let cursor = self.released_cursor.get();
        #[cfg(test)]
        self.record_gate_release(GateReleaseEvent::Enter {
            cursor,
            released,
            parked: self.parked.borrow().len(),
            gate_pending: self
                .book
                .borrow()
                .lanes
                .iter()
                .flatten()
                .map(|lane| lane.gate_pending)
                .sum(),
        });
        if released <= cursor {
            return;
        }
        let keys: Vec<ReplayTurnKey> = self.gate.borrow().released()[cursor..released].to_vec();
        self.released_cursor.set(released);
        for key in keys {
            let parked = self.parked.borrow_mut().remove(&(root_uuid, key));
            if let Some(parked) = parked {
                let config_ready = self.cfg.phase == AgenticPhase::Warmup
                    && self.cfg.zero_idle
                    && self.cfg.quota_per_lane.is_some()
                    && parked.kind == DispatchKind::Member;
                let mut queue_ready = false;
                {
                    let mut book = self.book.borrow_mut();
                    if let Some(instance) = book.lanes.get_mut(parked.lane).and_then(Option::as_mut)
                    {
                        #[cfg(test)]
                        let before = instance.gate_pending;
                        instance.gate_pending = instance.gate_pending.saturating_sub(1);
                        #[cfg(test)]
                        self.record_gate_release(GateReleaseEvent::Dequeued {
                            conversation: parked.turn.conversation_id().to_string(),
                            before,
                            after: instance.gate_pending,
                        });
                        let member = &instance.members[parked.occurrence];
                        // LIVE child releases queue behind the ready batch,
                        // including snapshot-seeded children. Roots, joins, and
                        // non-quota-pressure configurations remain inline.
                        queue_ready = config_ready
                            && parked.occurrence != 0
                            && member.state == MemberState::Live;
                    }
                }
                if !queue_ready {
                    self.issue_parked(
                        parked.lane,
                        parked.occurrence,
                        parked.turn,
                        parked.scheduled_ns,
                        parked.kind,
                    );
                    continue;
                }
                // Quota pressure releases a live child's parked turn into a
                // READY TASK, not an inline issue: the dispatch polls in spawn
                // order after this return's callback batch, so an already-ready
                // peer continuation queued by the same batch wins the closing
                // quota admission first (oracle return callback: branch-child
                // intercept before strategy dispatch; a nonempty gather resumes
                // behind already-queued tasks). Deliberately not a group timer:
                // an already-ready release has no future target for
                // cancel_pending or cap_pending_delay_for_group to act on. It
                // is a counted task under the scheduler's global abort-epoch
                // guard and keeps the timer path's pending_dispatch bookkeeping
                // for cutoff settlement. The parked key is already removed and
                // gate_pending decremented above: the task NEVER re-submits the
                // turn to the gate.
                {
                    let mut book = self.book.borrow_mut();
                    if let Some(instance) = book.lanes.get_mut(parked.lane).and_then(Option::as_mut)
                    {
                        instance.members[parked.occurrence].pending_dispatch = true;
                    }
                }
                #[cfg(test)]
                self.record_gate_release(GateReleaseEvent::Queued(
                    parked.turn.conversation_id().to_string(),
                ));
                let this = self.clone();
                self.runtime.scheduler().execute_async(Box::pin(async move {
                    #[cfg(test)]
                    this.record_gate_release(GateReleaseEvent::Polled(
                        parked.turn.conversation_id().to_string(),
                    ));
                    this.clear_pending_dispatch(parked.lane, parked.occurrence);
                    // A seeded initial dispatch uses oracle issue_credit with
                    // no on_refused hook. Once the GLOBAL wire budget closes,
                    // its released gate entry is gone and it has neither a
                    // returned credit nor a quota-deferred turn for handoff.
                    // Native seeding minted this identity before any issue;
                    // drop only that cold identity, not the logical child or
                    // its registration. No terminal/counter/join event occurred.
                    // A prior-turn/primer cursor and a lane-only quota deferral
                    // still carry their ordinary handoff state.
                    if this.quota_budget_latched.get() {
                        let mut book = this.book.borrow_mut();
                        if let Some(instance) =
                            book.lanes.get_mut(parked.lane).and_then(Option::as_mut)
                        {
                            let member = &mut instance.members[parked.occurrence];
                            if member.origin == RegistrationOrigin::Seeded
                                && member.state == MemberState::Live
                                && member.next_index == 0
                            {
                                member.session_id = None;
                                return;
                            }
                        }
                    }
                    // Oracle `_dispatch_child_turn_ready` rejects a ready child
                    // dispatch once sending stopped (the final quota admission
                    // latches the budget; a duration cutoff latches the drain).
                    // A causal child's FIRST dispatch refused this way
                    // truncates WITHOUT rolling its accepted spawn back and
                    // leaves no handoff frontier; an already-issued member's
                    // continuation keeps the ordinary quota deferral.
                    let refuse = (this.quota_budget_latched.get() || this.draining.get()) && {
                        let book = this.book.borrow();
                        book.lanes
                            .get(parked.lane)
                            .and_then(Option::as_ref)
                            .is_some_and(|instance| {
                                let member = &instance.members[parked.occurrence];
                                member.state == MemberState::Live
                                    && member.origin == RegistrationOrigin::Fired
                                    && member.next_index == 0
                            })
                    };
                    if refuse {
                        this.settle_member_refusal(parked.lane, parked.occurrence, true);
                        return;
                    }
                    this.issue_parked(
                        parked.lane,
                        parked.occurrence,
                        parked.turn,
                        parked.scheduled_ns,
                        parked.kind,
                    );
                }));
            }
        }
    }

    /// Materialize a metadata-only join only after its replay gate releases it.
    fn issue_parked(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: ParkedTurn,
        scheduled_ns: i64,
        kind: DispatchKind,
    ) -> Option<bool> {
        if !matches!(&turn, ParkedTurn::Built(_)) {
            if self.runtime.has_fatal_error() {
                return None;
            }
            // Cutoff still submits the logical key through the replay gate,
            // but must not build a body for a refused join at teardown.
            if !self.runtime.can_send_child_turn() {
                if kind == DispatchKind::Member {
                    self.settle_member_refusal(lane, occurrence, false);
                }
                return Some(false);
            }
            let valid = {
                let book = self.book.borrow();
                book.lanes
                    .get(lane)
                    .and_then(Option::as_ref)
                    .filter(|instance| match &turn {
                        ParkedTurn::UnbuiltContinuation { root_uuid, .. } => {
                            instance.root_uuid() == *root_uuid
                        }
                        _ => true,
                    })
                    .and_then(|instance| instance.members.get(occurrence))
                    .is_some_and(|member| {
                        member.state == MemberState::Live
                            && member.next_index == turn.turn_index()
                            && member.template_id == turn.conversation_id()
                    })
            };
            if !valid {
                return None;
            }
        }
        let turn = match turn {
            ParkedTurn::Built(turn) => turn,
            ParkedTurn::Unbuilt { .. } => {
                let Some(turn) = self.build_next(lane, occurrence) else {
                    self.settle_build_failure(lane, occurrence);
                    return None;
                };
                turn
            }
            ParkedTurn::UnbuiltContinuation {
                turn_index,
                num_turns,
                response,
                ..
            } => self.build_continuation(lane, occurrence, turn_index, num_turns, response)?,
        };
        Some(self.issue(lane, occurrence, turn, scheduled_ns, kind))
    }

    fn build_continuation(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        next_index: usize,
        num_turns: usize,
        response: aiperf_core::dispatch::turn::PreparedTurnResponse,
    ) -> Option<TurnToSend> {
        let session = {
            let book = self.book.borrow();
            let instance = book.lanes.get(lane).and_then(Option::as_ref)?;
            let member = &instance.members[occurrence];
            if next_index >= self.shapes[instance.shape_index].turn_count(&member.template_id) {
                return None;
            }
            member.session.clone()?
        };
        let options = self.identity_build_options(lane, occurrence, next_index)?;
        let mut turn = match session
            .backend
            .build_next_turn_at(&session, next_index, num_turns, response, options)
        {
            Ok(turn) => turn,
            Err(error) => {
                tracing::warn!(error = %error, "agentic continuation build failed; chain truncated");
                // An already-issued continuation has no first-mint rollback or
                // generic child-error hook, even when its body was deferred.
                let mut book = self.book.borrow_mut();
                if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                    instance.mark_terminal(occurrence);
                }
                drop(book);
                self.after_member_terminal(lane, occurrence);
                return None;
            }
        };
        if let Some(id) = options.request_id {
            turn.uuid = id;
        }
        self.stamp_identity(lane, occurrence, &mut turn);
        Some(turn)
    }

    /// Issue the turn through the instance's native tree-owner lease. Quota
    /// charging, `observe_issued`, and SPAWN-overlap child dispatch happen
    /// ONLY after the lease admits the issue. For member dispatch this returns
    /// admission; joins preserve the oracle's false return for an ISSUED final
    /// credit without treating that accepted work as a refusal.
    fn issue(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: TurnToSend,
        scheduled_ns: i64,
        kind: DispatchKind,
    ) -> bool {
        if self.runtime.has_fatal_error() {
            // A latched phase failure is not an ordinary child-refusal event.
            return false;
        }
        // Pressure quota: stable per lane across members and recycles; charged
        // only on admitted issue; deferred turns retain their exact logical
        // cursor (no body is retained).
        if let Some(limit) = self.cfg.quota_per_lane {
            let used = self.quota_used.borrow().get(&lane).copied().unwrap_or(0);
            if used >= limit {
                // The member keeps its unissued cursor and stays Live, so the
                // lane never recycles past a retained frontier and the logical
                // handoff carries the exact pending cursor.
                tracing::debug!(
                    lane,
                    conversation = %turn.conversation_id,
                    turn_index = turn.turn_index,
                    used,
                    limit,
                    "agentic warmup pressure quota deferral retained for handoff"
                );
                self.latch_quota_budget();
                if let Some(instance) = self
                    .book
                    .borrow_mut()
                    .lanes
                    .get_mut(lane)
                    .and_then(Option::as_mut)
                    && instance.members[occurrence].first_disposition == FirstDisposition::Pending
                {
                    instance.members[occurrence].first_disposition = FirstDisposition::Deferred;
                }
                // Quota-deferred is accepted for tracking (never suppressed).
                return true;
            }
        }
        if self.pressure_paces_lane(lane) {
            return self.admit_pressure_turn(lane, occurrence, turn, scheduled_ns, kind);
        }
        self.commit_issue(lane, occurrence, turn, scheduled_ns, kind, None)
    }

    fn commit_issue(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn: TurnToSend,
        scheduled_ns: i64,
        kind: DispatchKind,
        pressure_admission: Option<pressure::PressureAdmission>,
    ) -> bool {
        let turn_index = turn.turn_index;
        let turn_uuid = turn.uuid;
        let mut cancellation_identity = None;
        let this = self.clone();
        let issued = {
            let book = self.book.borrow();
            let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                drop(book);
                if let Some(admission) = pressure_admission {
                    self.retain_unsent_pressure(lane, occurrence, turn_uuid, admission);
                    return true;
                }
                return false;
            };
            if self.cfg.gate_active {
                let root_id = instance.root_id();
                if self.idle_watchdogs.borrow().contains_key(&*root_id) {
                    cancellation_identity = Some(turn.conversation_id.clone());
                }
            }
            let Some(lease) = instance.lease.as_ref() else {
                tracing::warn!(lane, occurrence, "agentic issue without an open lease");
                drop(book);
                if let Some(admission) = pressure_admission {
                    self.retain_unsent_pressure(lane, occurrence, turn_uuid, admission);
                    return true;
                }
                return false;
            };
            self.runtime.issue_tree_turn(
                lease,
                turn,
                scheduled_ns,
                None,
                Box::new(move |credit, outcome| {
                    Box::pin(async move {
                        this.on_return(lane, occurrence, credit, outcome).await;
                        this.finish_pressure_turn(credit.turn_uuid);
                        if this.cfg.phase == AgenticPhase::Profiling
                            && (this.runtime.has_fatal_error()
                                || !this.runtime.can_send_child_turn())
                        {
                            // TreeInFlight releases the CURRENT callback hold
                            // only after this handler returns. A separate local
                            // task observes that real release, never guesses it.
                            let retire = this.clone();
                            this.runtime.scheduler().execute_async(Box::pin(async move {
                                retire.retire_stopped_owners();
                            }));
                        }
                    })
                }),
            )
        };
        let Some(admission) = issued else {
            if let Some(admission) = pressure_admission {
                self.retain_unsent_pressure(lane, occurrence, turn_uuid, admission);
                return true;
            }
            if kind == DispatchKind::Join {
                // issue_credit has no on_refused child cleanup. In particular,
                // a nested join refusal must not satisfy its ancestor's join.
                return false;
            }
            self.settle_member_refusal(lane, occurrence, false);
            return false;
        };
        if let Some(idle) = &self.system_idle {
            idle.request_issued(turn_uuid);
        }
        {
            let mut book = self.book.borrow_mut();
            if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                if self.cfg.priming {
                    instance.members[occurrence].primer_done = true;
                }
                // A primer's wire activity is NOT a replay dispatch trial
                // (oracle baseline 626-768 predates seeding): only replay-stage
                // admissions mark the member issued/accepted.
                if !self.cfg.priming
                    && instance.members[occurrence].first_disposition == FirstDisposition::Pending
                {
                    instance.members[occurrence].first_disposition = FirstDisposition::Issued;
                }
            }
        }
        let root_id = {
            let book = self.book.borrow();
            match book.lanes.get(lane).and_then(Option::as_ref) {
                Some(instance) => instance.root_id(),
                None => return true,
            }
        };
        if self.cfg.gate_active {
            self.observe_root_issued(
                &root_id,
                cancellation_identity.as_deref(),
                turn_index as i64,
            );
        }
        if let Some(limit) = self.cfg.quota_per_lane
            && !self.cfg.priming
            && pressure_admission.is_none()
        {
            self.charge_quota(lane, limit);
        }
        if !self.cfg.priming {
            self.fire_branches_at_issue(lane, occurrence, turn_index, turn_uuid);
        }
        // Oracle issue_credit returns `not is_final_credit` for joins, even
        // though the final credit DID issue. Never run refusal cleanup for it.
        kind != DispatchKind::Join || !admission.is_final_credit
    }

    fn charge_quota(&self, lane: usize, limit: u32) {
        let reached_limit = {
            let mut used = self.quota_used.borrow_mut();
            let count = used.entry(lane).or_insert(0);
            *count += 1;
            *count == limit
        };
        if reached_limit {
            self.quota_pending_lanes
                .set(self.quota_pending_lanes.get() - 1);
        }
        self.latch_quota_budget();
    }

    fn latch_quota_budget(&self) {
        // Close new sessions at the final admission, before callbacks or branch
        // firing can recycle a lane. Deferred frontiers remain retainable.
        if self.quota_pending_lanes.get() == 0 && !self.quota_budget_latched.replace(true) {
            finish_accelerated(&self.gate);
        }
    }

    /// Refused-dispatch settlement shared by the issuer's admission refusal
    /// and the scoped gate-released first-dispatch refusal: no quota, no issue
    /// observation, no spawned children; the member settles terminally (oracle
    /// admission refusal semantics). A child refusal counts as truncated — and
    /// a CAUSAL child's first refusal also rolls its registration back (oracle
    /// 1115/1123 vs seeded retention at 932-950); gate retention or quota
    /// deferral already accepted the spawn (first_disposition Deferred), so
    /// the ledger keeps it. `rollback_identity` additionally clears the
    /// never-issued live identity: it carried no wire turn, so the refused
    /// member leaves the handoff projection (keyed on `session_id`) WITHOUT
    /// forging a cursor advance or completion. Callers pass
    /// `rollback_identity` only for a causal child's never-issued first
    /// dispatch refused after sending stopped (budget latch or drain cutoff).
    fn settle_member_refusal(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        rollback_identity: bool,
    ) {
        let mut book = self.book.borrow_mut();
        let mut child_outcome = None;
        if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
            // Joins never reach this helper (the issuer returns early); the
            // occurrence guard keeps the root member out of child accounting.
            if occurrence != 0 && instance.counts_child_stop(occurrence) {
                let member = &instance.members[occurrence];
                child_outcome = Some((member.origin, member.first_disposition));
            }
            instance.mark_terminal(occurrence);
            if rollback_identity {
                instance.members[occurrence].session_id = None;
            }
        }
        drop(book);
        if let Some((origin, disposition)) = child_outcome {
            #[cfg(test)]
            if disposition == FirstDisposition::Pending {
                self.first_dispatch_refusals
                    .set(self.first_dispatch_refusals.get() + 1);
            }
            self.ledger
                .borrow_mut()
                .child_truncated(origin, disposition);
        }
        self.after_member_terminal(lane, occurrence);
    }

    /// Install the runtime's per-turn captured HTTP-start observer.
    ///
    /// The callback is synchronous on the dispatch path; it only moves already
    /// activated at-issue SPAWN children onto their absolute deadline.
    pub(crate) fn install_transport_start_observer(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        self.runtime
            .set_transport_start_observer(Rc::new(move |turn_uuid, start_ns| {
                if let Some(driver) = weak.upgrade() {
                    driver.on_transport_start(turn_uuid, start_ns);
                }
            }));
    }

    /// Anchor deferred at-issue SPAWN children to the captured client HTTP
    /// start, as one absolute deadline per edge.
    ///
    /// A late start releases on receipt but never shifts or re-adds the
    /// recorded delay: `schedule_member` fires immediately when the target has
    /// already elapsed.
    fn on_transport_start(self: &Rc<Self>, turn_uuid: uuid::Uuid, start_ns: i64) {
        // A draining or completed phase must not schedule new work from the
        // start path. Leave the entry for the return-path fallback, which
        // routes it through the same parked-refusal accounting as a turn with
        // no reported start; a completed phase simply drops it at teardown.
        if self.phase_complete.get() || self.draining.get() {
            return;
        }
        let children = self.pending_issue_children.borrow_mut().remove(&turn_uuid);
        let Some(children) = children else {
            return;
        };
        for (lane, child, delay_ms, _admitted_ns) in children {
            let target_ns = start_ns.saturating_add((delay_ms.max(0.0) * NS_PER_MS) as i64);
            self.schedule_member(lane, child, target_ns);
        }
    }

    /// SPAWN-overlap branches declared by this turn fire at the admitted
    /// parent ISSUE, each child at `max(0, child_first_ts - parent_start)`
    /// after it (zero under pressure). FORK and non-overlap SPAWN wait for the
    /// return. Baseline primers never spawn (the caller gates on `priming`).
    ///
    /// The child's deadline is anchored to the parent's captured client HTTP
    /// start, not the admission instant: the children are registered here and
    /// released by [`Self::on_transport_start`]. The return path falls back to
    /// the admission anchor when the transport cannot report a start.
    fn fire_branches_at_issue(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn_index: usize,
        turn_uuid: uuid::Uuid,
    ) {
        let fired = self.fire_branches(lane, occurrence, turn_index, true);
        if fired.is_empty() {
            return;
        }
        let admitted_ns = self.runtime.now_ns();
        if !self.runtime.supports_transport_start() {
            // This transport cannot report the captured HTTP start. Keep the
            // issue-time overlap exactly as before: schedule now, never defer
            // to the return path (that would serialize an overlap child).
            for (child, delay_ms) in fired {
                self.schedule_member(
                    lane,
                    child,
                    admitted_ns.saturating_add((delay_ms.max(0.0) * NS_PER_MS) as i64),
                );
            }
            return;
        }
        self.pending_issue_children
            .borrow_mut()
            .entry(turn_uuid)
            .or_default()
            .extend(
                fired
                    .into_iter()
                    .map(|(child, delay_ms)| (lane, child, delay_ms, admitted_ns)),
            );
    }

    /// Branches declared by this turn that did not fire at issue fire at the
    /// parent's RETURN: FORK always immediately; non-overlap SPAWN at
    /// `max(0, child_first - branch_start)` (explicit start or child-min).
    /// Report post-mint immediate trials so the caller can settle their
    /// admission before deciding whether the parent must suspend. Unrelated
    /// ready callbacks retain their existing admission order.
    fn fire_branches_at_return(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn_index: usize,
    ) -> bool {
        let now = self.runtime.now_ns();
        let fired = self.fire_branches(lane, occurrence, turn_index, false);
        // Only children that reached a post-mint dispatch trial defer the
        // parent's own continuation (oracle: they entered the gather).
        let mut immediate_dispatched = false;
        for (child, delay_ms) in fired {
            let target_ns = now.saturating_add((delay_ms * NS_PER_MS) as i64);
            if delay_ms <= 0.0 {
                // Immediate return-children enter the ready queue in spawn order,
                // behind already-queued peers. An elapsed replay timer would add
                // another yield and let cutoff retirement precede this trial.
                immediate_dispatched |= self.schedule_fired_child(lane, child, target_ns);
            } else {
                self.schedule_member(lane, child, target_ns);
            }
        }
        immediate_dispatched
    }

    /// Fire the matching branches once, returning each newly activated child
    /// occurrence with its dispatch delay. Activation is dormant-only, so a
    /// branch admitted live by the initial snapshot is never re-dispatched.
    fn fire_branches(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        turn_index: usize,
        at_issue: bool,
    ) -> Vec<(usize, f64)> {
        let mut book = self.book.borrow_mut();
        let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
            return Vec::new();
        };
        let shape = &self.shapes[instance.shape_index];
        let mut fired = Vec::new();
        for branch_index in 0..shape.branches.len() {
            let branch = &shape.branches[branch_index];
            if branch.parent_occurrence != occurrence
                || branch.spec.declaring_turn_index != turn_index
            {
                continue;
            }
            let fire_now = if at_issue {
                !branch.spec.mode_fork && branch.spec.overlaps_parent_issue
            } else {
                true
            };
            if !fire_now {
                continue;
            }
            let branch_start = shape.branch_start_ms(branch);
            let (parent_start, _) = shape.declaration_facts(branch);
            // Registration events happen exactly once per branch fire (the
            // fired flag guards re-entry; `activated` is empty on a re-fire):
            // each newly live child occurrence counts as spawned, and each raw
            // child id with no canonical occurrence (ghost) counts as a failed
            // registration — errored, spawn unchanged (oracle
            // start_branch_child raise).
            let newly_fired = !instance.fired_branches[branch_index];
            let activated = match instance.fire_branch(shape, branch_index) {
                Ok(activated) => activated,
                Err(error) => {
                    drop(book);
                    self.runtime.record_fatal_error(anyhow::anyhow!(error));
                    return Vec::new();
                }
            };
            if newly_fired {
                let mut ledger = self.ledger.borrow_mut();
                for _ in &activated {
                    ledger.register_child();
                }
                let ghosts = branch
                    .spec
                    .child_session_ids
                    .len()
                    .saturating_sub(branch.child_occurrences.len());
                for _ in 0..ghosts {
                    ledger.child_errored();
                }
            }
            for child in activated {
                let child_template = &shape.members[child].template_id;
                let child_first = shape.first_timestamp_ms(child_template);
                let delay_ms = if self.cfg.zero_idle {
                    0.0
                } else if at_issue {
                    // Overlap SPAWN: relative to the parent's recorded start.
                    match (child_first, parent_start) {
                        (Some(child_ts), Some(parent_ts)) => (child_ts - parent_ts).max(0.0),
                        _ => 0.0,
                    }
                } else if branch.spec.mode_fork {
                    0.0 // FORK children dispatch at the actual parent return.
                } else {
                    match (child_first, branch_start) {
                        (Some(child_ts), Some(start)) => (child_ts - start).max(0.0),
                        _ => 0.0,
                    }
                };
                // A SPAWN child scheduled at a positive recorded offset counts
                // as delayed at schedule time (oracle 1263-1292; never
                // decremented, even if its dispatch is later refused).
                if newly_fired && !branch.spec.mode_fork && delay_ms > 0.0 {
                    self.ledger.borrow_mut().child_delayed();
                }
                fired.push((child, delay_ms));
            }
        }
        fired
    }

    fn complete_root(
        self: &Rc<Self>,
        root_uuid: uuid::Uuid,
        root_id: &str,
        key: ReplayTurnKey,
        conversation_id: &str,
    ) {
        let turn_index = key.turn_index;
        self.gate.borrow_mut().complete(root_id, key);
        if self.gate.borrow().releases_paused() {
            return;
        }
        let in_flight = { self.gate.borrow().root_in_flight(root_id) };
        match in_flight {
            Some(0) => self.arm_idle_watchdog(root_id),
            Some(in_flight) => emit_trace_idle_watchdog!(
                root_id,
                TraceIdleWatchdogDecision::NotArmedAfterCompletion {
                    conversation_id,
                    turn_index,
                    in_flight,
                },
            ),
            None => {}
        }
        // The oracle queues released tasks before its arm/log decision but
        // polls them afterward. Drain synchronously at that polling seam so an
        // immediately issued released turn cancels a freshly armed watchdog
        // and emits the same decision order.
        self.drain_released(root_uuid);
    }

    /// The terminal-return path: gate completion, cursor advance, join
    /// release, continuation chaining, causal branch firing, and drain/recycle.
    ///
    /// The settled pair is borrowed, not consumed: the terminal completion
    /// callback lends the runtime's own copy rather than handing over an owned
    /// one. The continuation response is projected from that borrow, so the
    /// reply text is cloned here rather than moved.
    async fn on_return(
        self: &Rc<Self>,
        lane: usize,
        occurrence: usize,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    ) {
        if let Some(idle) = &self.system_idle {
            idle.request_returned(credit.turn_uuid);
        }
        if self.phase_complete.get() {
            return;
        }
        self.observe_loop_return(lane, credit);
        // Fallback for a transport that cannot report the captured HTTP start:
        // release any still-deferred at-issue SPAWN children at the admission
        // anchor, exactly as the earlier path did. The start observer
        // normally drains this first.
        if let Some(children) = self
            .pending_issue_children
            .borrow_mut()
            .remove(&credit.turn_uuid)
        {
            for (lane, child, delay_ms, admitted_ns) in children {
                let target_ns = admitted_ns.saturating_add((delay_ms.max(0.0) * NS_PER_MS) as i64);
                self.schedule_member(lane, child, target_ns);
            }
        }
        let (root_uuid, root_id) = {
            let book = self.book.borrow();
            match book.lanes.get(lane).and_then(Option::as_ref) {
                Some(instance)
                    if credit.root_correlation_id.as_deref() == Some(&*instance.root_id())
                        && instance
                            .members
                            .get(occurrence)
                            .and_then(|member| member.session_id.as_deref())
                            == Some(credit.x_correlation_id.as_str()) =>
                {
                    (instance.root_uuid(), instance.root_id())
                }
                Some(_) => return,
                None => return,
            }
        };
        if occurrence != 0
            && outcome.completion_error
                == aiperf_core::model::exchange::measure::observe::CompletionError::Unknown
        {
            self.runtime.record_fatal_error(anyhow::anyhow!(
                "agentic child completion lacks authoritative error evidence"
            ));
            return;
        }
        let key = ReplayTurnKey {
            conversation_id: credit.conversation_id.clone(),
            turn_index: credit.turn_index as i64,
        };
        // The pinned oracle routes all warmup returns before profiling's
        // overflow stop. Warmup keeps
        // nonfinal children resumable; pressure admission still owns quota,
        // budget and refusal. Root warmup failures remain fatal below.
        let nonfinal_overflow = !credit.is_final_turn() && outcome.is_context_overflow();
        let terminal_overflow = nonfinal_overflow && self.cfg.phase == AgenticPhase::Profiling;
        let conversation_terminal = credit.is_final_turn() || terminal_overflow;
        {
            let mut book = self.book.borrow_mut();
            if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                let member = &mut instance.members[occurrence];
                if credit.turn_index + 1 > member.next_index {
                    member.next_index = credit.turn_index + 1;
                    member.skip_join_at = None;
                }
                if nonfinal_overflow && self.cfg.phase == AgenticPhase::Warmup && !self.cfg.priming
                {
                    // Overflow skips dynamic interception, not replay/quota
                    // admission. Retain that decision if this cursor defers.
                    member.skip_join_at = Some(member.next_index);
                }
            }
        }
        // A warmup root failure or workload/grace cancellation is fatal. An
        // explicit run cancellation instead retains the cancelled phase report;
        // it must not become a warmup failure while its discarded credit drains.
        // A genuine failed response remains fatal even if the run also cancels.
        let is_run_cancellation = outcome.terminal
            == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled
            && self.runtime.is_run_cancelled();
        if self.cfg.phase == AgenticPhase::Warmup
            && occurrence == 0
            && !is_run_cancellation
            && (outcome.completion_error
                == aiperf_core::model::exchange::measure::observe::CompletionError::Present
                || outcome.terminal
                    == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled)
        {
            // Name the conversation and carry the outcome's own error kind and
            // message: a bare terminal status cannot tell a server error from
            // a turn that failed on a worker group.
            let response = &outcome.model_response;
            let cause: String = match (&response.error_kind, &response.error_message) {
                (None, None) => "no error detail was reported".to_owned(),
                (kind, message) => format!(
                    "{}: {}",
                    kind.as_deref().unwrap_or("error"),
                    message.as_deref().unwrap_or("no message")
                ),
            }
            .chars()
            .take(1024)
            .collect();
            self.runtime.record_fatal_error(anyhow::anyhow!(
                "agentic warmup root turn {} failed: {:?} (conversation {}; {})",
                credit.turn_index,
                outcome.terminal,
                credit.conversation_id,
                cause
            ));
        }
        // Once scheduling has stopped, a late parent return must not recreate
        // branch registrations or a closed join gate. A nonfinal root join is
        // already closed by the ended phase; a nested join additionally uses
        // the child-dispatch authority. Final parents still fan out while child
        // dispatch remains open.
        let child_dispatch_open = self.runtime.can_send_child_turn();
        let parent_dispatch_open = if occurrence == 0 {
            self.runtime.can_issue(false)
        } else {
            child_dispatch_open
        };
        let depth_join_closed =
            !credit.is_final_turn() && (occurrence == 0 || !child_dispatch_open);
        let stop_late_parent_interception =
            self.runtime.has_phase_ended() && (!child_dispatch_open || depth_join_closed);
        // Causal branches fire on ANY return EXCEPT an overflow-stopped one or
        // the stopped interception above. Register them before terminal
        // drain/recycle can close this instance. Immediate trials are queued;
        // this live callback waits for their admission settlement below, not
        // for their backend responses.
        let fired_children =
            if !self.cfg.priming && !nonfinal_overflow && !stop_late_parent_interception {
                self.fire_branches_at_return(lane, occurrence, credit.turn_index)
            } else {
                false
            };
        if conversation_terminal {
            // Child terminal accounting (oracle: leaf at authored final turn
            // with an error-free outcome, errored on a final error, truncated
            // on an overflow stop; a member that never issued is not any of
            // these — its registration was already rolled back at refusal).
            enum ChildTerminal {
                Unclassified,
                Completed,
                Errored,
                Truncated,
            }
            let mut child_outcome = None;
            {
                let mut book = self.book.borrow_mut();
                if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                    let member = &instance.members[occurrence];
                    // A fail-fast-detached child counts no outcome and never
                    // re-cascades.
                    if occurrence != 0
                        && member.first_disposition != FirstDisposition::Pending
                        && !instance.is_fail_fast_detached(occurrence)
                    {
                        child_outcome = Some(if terminal_overflow {
                            ChildTerminal::Truncated
                        } else {
                            match outcome.completion_error {
                                aiperf_core::model::exchange::measure::observe::CompletionError::Absent => {
                                    ChildTerminal::Completed
                                }
                                aiperf_core::model::exchange::measure::observe::CompletionError::Present => {
                                    ChildTerminal::Errored
                                }
                                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown => {
                                    ChildTerminal::Unclassified
                                }
                            }
                        });
                    }
                    instance.mark_terminal(occurrence);
                }
            }
            let child_errored = matches!(child_outcome.as_ref(), Some(ChildTerminal::Errored));
            if let Some(outcome_kind) = child_outcome {
                let mut ledger = self.ledger.borrow_mut();
                match outcome_kind {
                    // Overflow stop with unplayed turns (oracle
                    // on_child_stopped): truncated, never a spawn rollback
                    // (the member already issued).
                    ChildTerminal::Truncated => {
                        ledger.child_truncated(RegistrationOrigin::Seeded, FirstDisposition::Issued)
                    }
                    ChildTerminal::Unclassified => {}
                    ChildTerminal::Errored => ledger.child_errored(),
                    ChildTerminal::Completed => ledger.child_completed(),
                }
            }
            // DAG-scoped fail-fast on a FINAL child error: see
            // `TreeInstance::fail_fast_abort_parent`.
            if self.cfg.fail_fast && child_errored {
                let cascade = {
                    let mut book = self.book.borrow_mut();
                    book.lanes
                        .get_mut(lane)
                        .and_then(Option::as_mut)
                        .and_then(|instance| {
                            let shape = &self.shapes[instance.shape_index];
                            let parent = shape.members[occurrence].parent_occurrence?;
                            Some((parent, instance.fail_fast_abort_parent(shape, parent)))
                        })
                };
                if let Some((parent, was_parked)) = cascade {
                    self.ledger.borrow_mut().parent_failed_due_to_child_error();
                    tracing::debug!(
                        lane,
                        parent,
                        errored = occurrence,
                        was_parked,
                        "agentic DAG fail-fast abandoned a parent after a final child error"
                    );
                }
            }
            // The child hook releases joins BEFORE completing the replay
            // frontier (the oracle's callback hook). A newly released
            // join may still be retained on this very child's final turn.
            self.release_ready_joins(lane);
        }
        if self.cfg.gate_active {
            self.complete_root(root_uuid, &root_id, key, &credit.conversation_id);
        }
        if fired_children {
            // Admission and rollback are synchronous inside the queued child
            // trials. Wait behind that batch, not for backend responses, before
            // deciding whether this parent still needs to suspend. Completing the
            // replay frontier above lets those trials pass their dependency gate.
            let (complete, completed) = tokio::sync::oneshot::channel();
            self.runtime.scheduler().execute_async(Box::pin(async move {
                let _ = complete.send(());
            }));
            if completed.await.is_err()
                || self.phase_complete.get()
                || !self
                    .book
                    .borrow()
                    .lanes
                    .get(lane)
                    .and_then(Option::as_ref)
                    .is_some_and(|instance| instance.root_uuid() == root_uuid)
            {
                return;
            }
        }
        if conversation_terminal {
            self.after_member_terminal(lane, occurrence);
            return;
        }
        if !self.cfg.chain || self.runtime.has_fatal_error() {
            return;
        }
        if self.cfg.phase == AgenticPhase::Profiling && occurrence != 0 {
            let intercepted = {
                let book = self.book.borrow();
                let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                    return;
                };
                !stop_late_parent_interception
                    && instance
                        .waiting_join(&self.shapes[instance.shape_index], occurrence)
                        .is_some()
            };
            // Oracle callback hook: a join intercept
            // takes precedence. Otherwise a stopped nonfinal CHILD settles
            // now, without building/capturing/arming another continuation.
            // Use the very same child-specific admission authority as native
            // issuance, never the root/session can_issue gate or a count guess.
            if !intercepted && !self.runtime.can_send_child_turn() {
                let registration = {
                    let mut book = self.book.borrow_mut();
                    let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) else {
                        return;
                    };
                    let member = &instance.members[occurrence];
                    let registration = (member.first_disposition != FirstDisposition::Pending
                        && instance.counts_child_stop(occurrence))
                    .then_some((member.origin, member.first_disposition));
                    instance.mark_terminal(occurrence);
                    registration
                };
                if let Some((origin, disposition)) = registration {
                    self.ledger
                        .borrow_mut()
                        .child_truncated(origin, disposition);
                }
                self.after_member_terminal(lane, occurrence);
                return;
            }
        }
        let next_index = credit.turn_index + 1;
        // A blocked live join starts its replay delay at suspension, after
        // logical return-child registration, not at the transport response end.
        // Capture this decision before reply preparation can yield or children
        // can complete; release must not restart the deadline.
        let blocked_target = {
            let book = self.book.borrow();
            let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                return;
            };
            let shape = &self.shapes[instance.shape_index];
            instance
                .waiting_join(shape, occurrence)
                .filter(|_| !stop_late_parent_interception)
                .map(|_| {
                    let delay_ms = if self.cfg.zero_idle {
                        0.0
                    } else {
                        shape.continuation_delay_ms(
                            &instance.members[occurrence].template_id,
                            next_index,
                        )
                    };
                    let target_ns = self
                        .runtime
                        .now_ns()
                        .saturating_add((delay_ms.max(0.0) * NS_PER_MS) as i64);
                    (target_ns, instance.fail_fast_cascade_count(occurrence))
                })
        };
        // Prepare the actual prior return once. Blocked continuations retain
        // this response, not a body, through child/deadline and replay gates.
        let end_ns = outcome.end_ns;
        let capture = {
            let book = self.book.borrow();
            let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                return;
            };
            let Some(session) = instance.members[occurrence].session.clone() else {
                return;
            };
            drop(book);
            session
                .backend
                .prepare_reply_capture(outcome.to_turn_response())
        };
        let response = match capture.await {
            Ok(response) => response,
            Err(error) => {
                tracing::warn!(error = %error, "agentic reply capture failed; chain truncated");
                let mut book = self.book.borrow_mut();
                if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                    instance.mark_terminal(occurrence);
                }
                drop(book);
                self.after_member_terminal(lane, occurrence);
                return;
            }
        };
        if self.runtime.has_fatal_error() {
            return;
        }
        if let Some((target_ns, cascades_at_block)) = blocked_target {
            let (valid, cascaded) = {
                let book = self.book.borrow();
                book.lanes
                    .get(lane)
                    .and_then(Option::as_ref)
                    .filter(|instance| instance.root_uuid() == root_uuid)
                    .and_then(|instance| {
                        let member = instance.members.get(occurrence)?;
                        Some((
                            member.state == MemberState::Live
                                && member.next_index == next_index
                                && member.session_id.as_deref()
                                    == Some(credit.x_correlation_id.as_str()),
                            instance.fail_fast_cascade_count(occurrence) > cascades_at_block,
                        ))
                    })
                    .unwrap_or((false, false))
            };
            if valid && cascaded {
                // A fail-fast cascade on this parent ran while its reply was
                // being prepared. The blocked decision was already taken, so
                // the cascade dropped an active join: the parent is suspended
                // and abandoned exactly as if it had parked first (see
                // `TreeInstance::fail_fast_abort_parent`).
                self.ledger
                    .borrow_mut()
                    .parent_suspended(root_uuid, occurrence, next_index);
                if let Some(instance) = self
                    .book
                    .borrow_mut()
                    .lanes
                    .get_mut(lane)
                    .and_then(Option::as_mut)
                {
                    instance.abandon_fail_fast_parent(occurrence);
                }
                self.recheck_drain(lane);
            } else if valid {
                self.park_join(
                    lane,
                    occurrence,
                    ParkedTurn::UnbuiltContinuation {
                        root_uuid,
                        conversation_id: credit.conversation_id.clone(),
                        turn_index: next_index,
                        num_turns: credit.num_turns,
                        response,
                    },
                    target_ns,
                );
            }
            return;
        }
        let Some(next_turn) =
            self.build_continuation(lane, occurrence, next_index, credit.num_turns, response)
        else {
            return;
        };
        let delay_ms = {
            let book = self.book.borrow();
            let Some(instance) = book.lanes.get(lane).and_then(Option::as_ref) else {
                return;
            };
            let member = &instance.members[occurrence];
            if self.cfg.zero_idle {
                0.0
            } else {
                self.shapes[instance.shape_index]
                    .continuation_delay_ms(&member.template_id, next_index)
            }
        };
        let target = end_ns.saturating_add((delay_ms.max(0.0) * NS_PER_MS) as i64);
        // The stopped interception also leaves ordinary continuation admission
        // intact: a closed parent arms no future refusal timer, while an open
        // parent follows the default non-join dispatch path.
        if !self.draining.get()
            && !self.phase_complete.get()
            && (!stop_late_parent_interception || parent_dispatch_open)
        {
            if self.cfg.phase == AgenticPhase::Warmup && self.cfg.zero_idle && !fired_children {
                // Pressure continuations enter admission in this return callback.
                // An already-ready peer return can consume the final quota before
                // a drained lane's separately queued recycle checks admission.
                self.submit_or_issue(
                    lane,
                    occurrence,
                    ParkedTurn::Built(next_turn),
                    target,
                    DispatchKind::Member,
                );
            } else {
                // A nonempty return-child gather defers this parent behind
                // the callback batch, including a peer's queued recycle. Keep
                // the replay timer's deferral even for an elapsed quota target;
                // source-batch ready FIFO does not model this separate stage.
                self.schedule_dispatch(
                    lane,
                    occurrence,
                    next_turn,
                    target,
                    DispatchScheduling::ReplayTimer,
                );
            }
        }
    }

    /// A member went terminal: re-evaluate parked joins (a child terminal may
    /// release a parent join) and recycle the lane once the whole tree has
    /// drained — every member settled, no parked joins, no gate-retained
    /// turns, no armed dispatch/deadline timers (oracle `_on_tree_drained`).
    fn after_member_terminal(self: &Rc<Self>, lane: usize, _occurrence: usize) {
        self.recheck_drain(lane);
    }

    /// Release ready joins and recycle the lane if its tree has drained. Also
    /// used where no member went terminal (an abandoned fail-fast parent).
    fn recheck_drain(self: &Rc<Self>, lane: usize) {
        if self.phase_complete.get() {
            return;
        }
        self.release_ready_joins(lane);
        let drained_root = {
            let book = self.book.borrow();
            book.lanes
                .get(lane)
                .and_then(Option::as_ref)
                .filter(|instance| !instance.has_pending_work(&self.shapes[instance.shape_index]))
                .map(|instance| instance.root_uuid())
        };
        let Some(root_uuid) = drained_root else {
            return;
        };
        if self.cfg.gate_active {
            self.close_root(&root_uuid.to_string());
        }
        // Release the drained owner's slot independently of whether another
        // session may start. The current callback's TreeInFlight hold still
        // prevents retirement until this return actually settles. Close outside
        // the book borrow: owner retirement invokes dispatcher/session cleanup.
        let lease = {
            let mut book = self.book.borrow_mut();
            book.lanes
                .get_mut(lane)
                .and_then(Option::as_mut)
                .filter(|instance| instance.root_uuid() == root_uuid)
                .and_then(|instance| instance.lease.take())
        };
        if let Some(lease) = lease
            && let TreeOwnerCloseStatus::Retired(Err(error)) = lease.close(SessionEnd::Finished)
        {
            tracing::warn!(error = %error, lane, "tree owner retire failed at drain");
        }
        if !self.cfg.recycle_on_drain {
            return;
        }
        let key = (lane, root_uuid);
        if !self.pending_recycles.borrow_mut().insert(key) {
            return;
        }
        let pending = PendingRecycle {
            pending: self.pending_recycles.clone(),
            key,
        };
        let this = self.clone();
        // Oracle schedule_later(0) creates a task; it does not draw inside the
        // draining return. execute_async has that ownership boundary without
        // adding the elapsed-timer yield used by timed replay dispatches.
        self.runtime.scheduler().execute_async(Box::pin(async move {
            let _pending = pending;
            if this.phase_complete.get()
                || this.draining.get()
                || this.runtime.has_fatal_error()
                || !this.runtime.can_issue(true)
                || (this.cfg.quota_per_lane.is_some() && this.quota_budget_latched.get())
            {
                return;
            }
            let still_drained = {
                let book = this.book.borrow();
                book.lanes
                    .get(lane)
                    .and_then(Option::as_ref)
                    .is_some_and(|instance| {
                        instance.root_uuid() == root_uuid
                            && !instance.has_pending_work(&this.shapes[instance.shape_index])
                    })
            };
            if still_drained {
                this.recycle_lane(lane);
            }
        }));
    }

    /// Recycle an admission-checked drained lane whose old lease is closed:
    /// draw the next SPAWNABLE root from the shared sampler (unspawnable roots are
    /// skipped inside one bounded pass, each examined position consuming a draw) and
    /// realize a fresh turn-0 tree (fresh UUID
    /// graph, fresh marker pass, origin at the root's first recorded
    /// timestamp), and dispatch its root immediately (oracle
    /// `_dispatch_recycled_on_lane`; children fire causally).
    fn recycle_lane(self: &Rc<Self>, lane: usize) {
        let Some(root) = self
            .book
            .borrow_mut()
            .draw_recycle_root(lane, &self.plan, |root| {
                self.shape_by_root
                    .get(root)
                    .is_some_and(|&index| self.shapes[index].root_turn_count() > 0)
            })
        else {
            return;
        };
        tracing::debug!(
            phase = ?self.cfg.phase,
            lane,
            draw = self.book.borrow().recycle_draws,
            root = %root,
            "agentic lane recycle drew next root"
        );
        let planned = {
            let Some(shape_index) = self.shape_by_root.get(&root).copied() else {
                tracing::warn!(lane, root = %root, "recycle root has no tree shape");
                return;
            };
            self.shapes[shape_index].root_turn_count() as u64
        };
        // Admit before realizing so a refused admission (session cap / stop)
        // never mints an identity graph or burns a marker pass — an orderly
        // cutoff leaves the lane drained, not a fatal error.
        let root_uuid = match self.book.borrow().recycle_root_uuid(lane, &root) {
            Ok(id) => id,
            Err(error) => {
                self.runtime.record_fatal_error(anyhow::anyhow!(error));
                return;
            }
        };
        let lease = match self.runtime.try_open_tree_owner(root_uuid, planned) {
            Ok(lease) => lease,
            Err(TreeOwnerAdmissionError::Refused(_)) => return,
            Err(error) => {
                self.runtime.record_fatal_error(anyhow::anyhow!(
                    "recycled tree owner admission failed: {error}"
                ));
                return;
            }
        };
        {
            let mut book = self.book.borrow_mut();
            let was_absent = book.lanes[lane].is_none();
            if let Err(error) =
                book.realize_recycle(lane, &root, root_uuid, &self.shapes, &self.shape_by_root)
            {
                self.runtime.record_fatal_error(anyhow::anyhow!(error));
                drop(book);
                drop(lease);
                return;
            }
            if let Some(instance) = book.lanes.get_mut(lane).and_then(Option::as_mut) {
                instance.lease = Some(lease);
            }
            if was_absent
                && self.cfg.quota_per_lane.is_some_and(|limit| {
                    self.quota_used.borrow().get(&lane).copied().unwrap_or(0) < limit
                })
            {
                self.quota_pending_lanes
                    .set(self.quota_pending_lanes.get() + 1);
            }
        }
        let now = self.runtime.now_ns();
        self.schedule_member(lane, 0, now);
    }

    /// Whether every lane's instance has fully drained (used by the pressure
    /// finalize path).
    #[cfg(any(test, feature = "test-util"))]
    pub fn lanes_drained(&self) -> bool {
        let book = self.book.borrow();
        book.lanes
            .iter()
            .flatten()
            .all(|instance| !instance.has_pending_work(&self.shapes[instance.shape_index]))
    }
}

#[cfg(test)]
mod request_identity_phase_tests {
    use super::*;

    #[test]
    fn precomputed_request_domains_preserve_all_current_phase_and_primer_bytes() {
        for (phase, priming, expected) in [
            (AgenticPhase::Warmup, false, "source:Warmup:Warmup:replay"),
            (AgenticPhase::Warmup, true, "source:Warmup:Warmup:primer"),
            (
                AgenticPhase::Profiling,
                false,
                "source:Warmup:Profiling:replay",
            ),
            (
                AgenticPhase::Profiling,
                true,
                "source:Warmup:Profiling:primer",
            ),
        ] {
            // A handed-off instance keeps its original scope even when its
            // issuing driver changes phase. No delimiter is normalized away.
            assert_eq!(
                request_identity_phase("source:Warmup", phase, priming),
                expected
            );
        }
    }
}
