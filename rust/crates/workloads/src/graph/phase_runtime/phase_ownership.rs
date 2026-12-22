// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual graph phase state shared by preparation, execution and terminal drain.

use super::*;
use crate::graph::phase::GraphLaneLedger;

/// Run-scoped cells behind [`GraphMeasuredTraceTotals`], shared by every
/// phase's progress tracker and updated at each terminal trace result.
#[derive(Default)]
pub struct GraphMeasuredTraceCells {
    pub(super) completed: Cell<u64>,
    pub(super) trial_local_failed: Cell<u64>,
}

/// Prepared placement and workload state consumed by the original phase factory.
pub struct PreparedGraphPhase {
    pub(super) allocation: crate::graph::placement::PreparedGraphAllocation,
    pub(super) phase_identity: PhaseIdentity,
    pub(super) workload: GraphWorkload,
    pub(super) placement: Rc<ObservedRunnerGraphPlacement>,
    pub(super) events: mpsc::UnboundedReceiver<GraphExecutionEvent>,
    pub(super) intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    pub(super) session_slots: Option<Rc<SlotPool>>,
    pub(super) prefill_initial: Option<usize>,
    pub(super) controller: Rc<dyn ScheduledPhaseController>,
    pub(super) failures: Rc<GraphPhaseFailures>,
    pub(super) adaptive: Option<AdaptiveRunConfig>,
    pub(super) controller_sampler: Option<SharedWindowSampler>,
    pub(super) control_gate: Option<Rc<crate::graph::credit_work::directive::GraphPhaseControl>>,
    pub(super) warmup_directive: bool,
    pub(super) credit_drain: Option<ControllerGraphLane>,
    /// Whether this phase contributes to warmup-failure accounting.
    pub(super) is_warmup: bool,
    /// Whether a profiling `fixed_schedule` phase drives this phase's replay.
    /// Scoped per phase: the recorded-timeline floor and the sending-cutoff
    /// join release apply to profiling only.
    pub(super) fixed_schedule: bool,
    /// Cache-pressure recycle inputs for an extended warmup.
    pub(super) pressure: Option<PreparedPressureRecycle>,
    /// Inputs for rebuilding profiling at a warmup handoff frontier.
    pub(super) resume: Option<ProfilingResume>,
    /// Only the designated receiver may consume the warmup's finalized payload.
    pub(super) required_handoff: Option<RequiredGraphHandoff>,
    /// Traces whose DAG child chain a stop condition truncated, written by the
    /// worker threads and read once at trace completion.
    pub(super) dag_child_truncations: DagChildTruncationLedger,
    /// The AgentPerf v2 loop lane driver, on a loop run's profiling phase.
    pub(super) loop_replay: Option<LoopDriver>,
}

/// Per-lane live-instance identity and executed-node frontier.
/// One actual graph record retained with its trace identity.
pub struct CapturedGraphRecord {
    pub(super) trace_id: String,
    pub(super) record: CapturedRecord,
}

/// Actual workload task and terminal-drain completion state.
#[derive(Default)]
pub struct GraphWorkloadCompletion {
    pub(super) started: Cell<bool>,
    pub(super) drained: Cell<bool>,
    pub(super) execution_failed: Cell<bool>,
    pub(super) forced: Cell<bool>,
    pub(super) result: RefCell<Option<Result<(), String>>>,
    pub(super) task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    pub(super) notify: Notify,
}

/// Complete actual execution-factory state; every field is supplied by its caller.
pub struct GraphPhaseExecutionFactory {
    /// Consume-once prepared phases keyed by execution index.
    pub phases: RefCell<HashMap<usize, PreparedGraphPhase>>,
    /// Actual workload completion cells shared with the terminal observer.
    pub completions: Rc<RefCell<BTreeMap<usize, Rc<GraphWorkloadCompletion>>>>,
    /// Prepared phase-local sidecar owners.
    pub sidecars: RefCell<HashMap<usize, Vec<Rc<dyn ScheduledPhaseSidecar>>>>,
    /// Placements retained for the complete run lifetime.
    pub placements: Vec<Rc<dyn TracePlacement>>,
    /// Actual captured records shared with the run collector.
    pub captured: Rc<RefCell<Vec<CapturedGraphRecord>>>,
    /// Run-owned replay supplement facts.
    pub supplement: Rc<RefCell<GraphPhaseSupplement>>,
    /// Caller-supplied terminal observation callback.
    pub terminal_callback: Option<GraphTraceTerminalCallback>,
    /// Caller-supplied native record observation callback.
    pub record_callback: Option<GraphRecordCallback>,
    /// Actual aggregate workload completion and failure counters.
    pub outcome: Rc<RefCell<GraphWorkloadReport>>,
    /// Run-scoped measured-trace totals shared with every phase's progress
    /// tracker; folded into the run output for the containment boundary guard.
    pub measured: Rc<GraphMeasuredTraceCells>,
    /// Run-scoped ledger of terminal WARMUP-phase trace failures, consumed by
    /// [`run_graph_phases`] to abort before PROFILING.
    pub warmup_failed_trace_ids: Rc<RefCell<Vec<String>>>,
    /// Warmup lane ledger used to construct the drain frontier.
    pub warmup_lane_ledger: Rc<RefCell<Option<Rc<GraphLaneLedger>>>>,
    /// Consume-once warmup-to-profiling handoff slot.
    pub warmup_handoff: Rc<RefCell<Option<GraphWarmupHandoff>>>,
    /// Autonomous ordinary warmup phases whose immediate follower requested a full pass.
    pub ordinary_full_pass_warmups: HashSet<usize>,
    /// Run-scoped DAG branch tally accumulator shared with every phase's
    /// progress tracker.
    pub branch_tally: Rc<RefCell<Option<BranchStats>>>,
}

/// Drained ordinary execution failure with the real records and terminal phase facts.
#[derive(thiserror::Error)]
#[error("{source}")]
pub struct GraphPhaseRunFailure {
    /// The original ordinary execution failure.
    pub source: anyhow::Error,
    /// Execution phase that failed.
    pub phase_index: usize,
    /// The actual drained partial result.
    pub partial: Box<GraphPhaseRunOutput>,
}
