// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral graph phase orchestration.
//!
//! Authored root selection, arrival, admission, lifecycle, ramps, adaptive
//! control, exact node/trace terminal accounting, and reporting records live
//! here once. Online HTTP and in-process offline simulation inject only a
//! phase-local whole-trace execution backend.

use std::cell::{Cell, RefCell};
#[cfg(test)]
use std::collections::BTreeSet;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use crate::graph::errors::TraceError;
use crate::graph::executor::RecordedSchedule;
#[cfg(test)]
use crate::graph::phase::GraphLaneIdentity;
use crate::graph::phase::loop_replay::LoopReplay;
#[cfg(test)]
use crate::graph::phase::plan::single_trace_parsed;
use crate::graph::phase::plan::{
    apply_tstar_split, apply_tstar_split_into, build_warmup_handoff,
    graph_phase_uses_session_admission, log_dataset_wrap_observability, phase_programs,
    recorded_replay_programs, static_graph_plans, uniform_prepared_graph_allocation,
    validate_dataset_wrap_policy,
};
use crate::graph::phase::pressure::{
    PreparedPressureRecycle, PressureLaneFault, PressureLanePlanFault, PressureLaneReturn,
    PressureLaneStep, build_pressure_recycle, is_lane_prime_warmup, plan_pressure_lanes,
    pressure_template_occurrences,
};
#[cfg(test)]
use crate::graph::phase::pressure::{
    PressureDraw, PressureTemplate, is_unbound_warmup, plan_trace_duration_us,
    pressure_plan_for_lane, pressure_resolve_lane_count, pressure_resolve_pass0_lanes,
    profiling_plan_for_lane, profiling_sample_lane_tstar, quota_recycle_plan, sample_lane_tstar,
    sample_plan_tstar,
};
#[cfg(test)]
use crate::graph::phase::resume::LaneResumePlan;
use crate::graph::phase::resume::{
    LaneResumeGraphTraceSource, WireCappedGraphTraceSource,
    build_graph_program_source_for_partition, build_graph_trace_source_for_partition,
    build_profiling_resume_lane_plans, build_stream_paced_source,
    trace_instance_sequence_for_partition,
};
use crate::graph::phase::{
    GraphLaneLedger, is_graph_warmup_directive, unbound_warmup_deadline_sec,
};
#[cfg(test)]
use crate::graph::snapshot::{chop_trie_at_tstar, rewrite_for_warmup};
use crate::graph::stream_source::StreamAnchorBoard;
#[cfg(test)]
use crate::graph::tstar::{PermutationDraw, TStarSampler, WindowTStarSampler};
use crate::graph::warmup_handoff::GraphWarmupHandoff;
#[cfg(test)]
use crate::graph::warmup_handoff::LaneHandoff;
#[cfg(test)]
use crate::graph::workload::CyclingGraphTraceSource;
#[cfg(test)]
use crate::graph::workload::GraphWorkloadError;
use crate::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use crate::timing::ScheduledPhaseController;
use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::host_probe::memory_footprint::{
    MemoryFootprint, MemoryFootprintSource, MemoryTracker,
};
#[cfg(test)]
use aiperf_core::model::graph::driver::StreamStart;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::metrics::Phase as MetricsPhase;
use aiperf_core::model::report::report_output::BranchStats;
use {
    crate::adaptive::AdaptiveControlVariable, crate::adaptive::AdaptiveRunConfig,
    crate::adaptive::build_adaptive_scale,
};
use {
    crate::adaptive::AdaptiveError, crate::adaptive::ControlActuator,
    crate::adaptive::ControlSnapshot, crate::adaptive::RequestRateActuator,
    crate::adaptive::SessionConcurrencyActuator, crate::adaptive::SharedWindowSampler,
    crate::adaptive::SlotPool, crate::adaptive::TumblingWindowSampler,
    crate::adaptive::make_interval_generator,
};
use {crate::graph::execution::TraceCompletion, crate::graph::execution::TracePlacement};
use {
    crate::graph::policy::ContinueRunFailurePolicy, crate::graph::policy::FailFastRunFailurePolicy,
    crate::graph::policy::RunFailurePolicy,
};
use {
    crate::graph::supplement::GraphPhaseSupplement,
    crate::graph::supplement::TraceTerminalSupplement,
};
use {
    crate::graph::workload::GraphArrivalPolicy,
    crate::graph::workload::GraphTraceCompletionReporter,
    crate::graph::workload::GraphTraceInstanceSequence,
    crate::graph::workload::GraphTraceRunResult, crate::graph::workload::GraphTraceSource,
    crate::graph::workload::GraphWorkload, crate::graph::workload::GraphWorkloadObserver,
    crate::graph::workload::GraphWorkloadReport, crate::graph::workload::ImmediateGraphArrival,
    crate::graph::workload::IntervalGraphArrival, crate::graph::workload::ScheduledGraphArrival,
    crate::graph::workload::SlotPoolTraceAdmission, crate::graph::workload::TraceAdmissionInfo,
};
use {
    crate::scheduled_phase::runtime::finish_phase_sidecars,
    crate::scheduled_phase::runtime::start_phase_sidecars,
};
use {
    aiperf_core::model::distributed::ModuloWorkerGroupPartition,
    aiperf_core::model::distributed::WorkerGroupPartition,
};
use {
    aiperf_core::model::graph::model::GraphTracePlan,
    aiperf_core::model::graph::model::GraphTraceProgram,
};
use {aiperf_core::rng::RngRoot, aiperf_core::rng::namespace};

use crate::graph::credit_work::ControllerGraphLane;
#[cfg(test)]
use crate::graph::workload::PartitionedGraphTraceSource;
#[cfg(test)]
use crate::timing::NoopPhaseObserver;
use anyhow::{Context, Result, anyhow, bail, ensure};
use tokio::sync::{Notify, mpsc};
use uuid::Uuid;
use {
    crate::scheduling::memory_inventory::MemoryCensusTrigger,
    crate::scheduling::memory_inventory::MemoryInventoryCensus,
    crate::scheduling::memory_inventory::MemoryInventoryPublication,
    crate::scheduling::memory_inventory::MemoryInventorySink,
    crate::scheduling::memory_inventory::MemoryWorkerCensusEntry,
    crate::scheduling::memory_inventory::memory_inventory_coverage,
};
use {
    crate::timing::ClockPhaseOrchestrator, crate::timing::ClockPhaseRunnerFactory,
    crate::timing::GracePeriod, crate::timing::LocalPhaseFuture, crate::timing::PhaseBranchStats,
    crate::timing::PhaseConfig, crate::timing::PhaseContext, crate::timing::PhaseExecution,
    crate::timing::PhaseExecutionError, crate::timing::PhaseExecutionFactory,
    crate::timing::PhaseLiveCounters, crate::timing::PhaseObserver, crate::timing::PhaseReturn,
    crate::timing::PhaseSend, crate::timing::PhaseStats, crate::timing::RampDriver,
    crate::timing::ReleasedStuckSlots,
};

use crate::graph::tstar::GraphSamplingStrategy;
use crate::graph::tstar::TStarWindow;
use crate::input::graph_input::LazyGraphTraceSourceFactory;
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::protocol::runner_v2::FailureStageV2;

use {
    crate::graph::events::ChannelRunnerGraphExecutionEventSink,
    crate::graph::events::GraphExecutionEvent, crate::graph::events::GraphExecutionEventSink,
    crate::graph::events::GraphReportSessionSequence,
    crate::graph::events::ObservedRunnerGraphPlacement, crate::graph::policy::DagChildStopConfig,
    crate::graph::policy::GraphCancellationConfig,
};
use {crate::graph::policy::DagChildTruncationLedger, crate::graph::policy::GraphRequestBudget};
use {
    crate::phase_decision::ramp::AdaptiveScheduledPhaseController,
    crate::phase_decision::ramp::integer_adaptive_bound,
    crate::phase_decision::ramp::push_concurrency_ramp_driver,
    crate::phase_decision::ramp::push_rate_ramp_driver, crate::phase_decision::ramp::ramp_strategy,
    crate::scheduled_phase::adaptive::adaptive_run_config,
    crate::scheduled_phase::policy::metrics_phase, crate::scheduled_phase::policy::phase_config,
    crate::scheduled_phase::policy::phase_seamless_to_next,
};
use {
    crate::scheduling::phase_identity::PhaseIdentity,
    crate::scheduling::phase_identity::phase_identity_from_spec,
};
use {
    crate::scheduling::time_units::seconds_to_ns, crate::scheduling::time_units::seconds_to_u64_ns,
};
use {crate::timing::PhaseKind, crate::timing::RunState, crate::timing::StopChecker};
use {
    aiperf_core::protocol::runner_v2::event::MemoryInventoryClassV2,
    aiperf_core::protocol::runner_v2::event::MemoryInventoryPointV2,
};

/// Backend-owned inputs for one already lowered graph phase.
pub struct GraphPhaseBackendConfig {
    /// Effective run seed; seedless request identity uses zero.
    pub run_seed: u64,
    /// Original optional run root, retained for Python-compatible sampling.
    pub rng_root: RngRoot,
    /// Execution phase index, including lowering-synthesized warmup phases.
    pub phase_index: usize,
    /// Native worker-group coordinates resolved once by the phase owner.
    pub identity_partition: Option<ModuloWorkerGroupPartition>,
    pub metrics_phase: MetricsPhase,
    pub prefill_concurrency: Option<usize>,
    pub cancellation: Option<GraphCancellationConfig>,
    pub events: Arc<dyn GraphExecutionEventSink>,
    /// Per-node DAG child stop gating for this phase. Backends that dispatch on
    /// worker OS threads read the run state through the mirror it carries.
    pub dag_child_stop: Option<DagChildStopConfig>,
    /// The recorded schedule this phase replays ([`phase_recorded_schedule`]),
    /// the same value its workload binds. The online backend factory derives
    /// the executors' recorded-timeline floors and the inert
    /// `--ignore-trace-delays` opt-out from it. The hosted seam
    /// (`crate::hosted`) does not read it, applies no recorded-timeline floors
    /// for any format, and therefore refuses a `dag_jsonl` fixed schedule.
    pub recorded_schedule: RecordedSchedule,
}

impl GraphPhaseBackendConfig {
    /// Whether the phase coordinator counts admitted wire nodes from ordered
    /// issue events. Always true: an uncapped trace's planned node count is not
    /// the number of requests the run will make — a duration- or session-bounded
    /// phase admits traces it never finishes — so booking the plan at admission
    /// reported a whole planned workload as sent. A backend that bypasses the
    /// native dispatch policies must emit `GraphExecutionEvent::NodeIssued` per
    /// node itself, or the coordinator's expected-node accounting never advances
    /// past zero.
    pub fn counts_nodes_on_dispatch(&self) -> bool {
        true
    }

    /// The phase's shared wire-request cap and its truncation ledger, when the
    /// phase is request-capped. A backend that bypasses the native dispatch
    /// policies but emits `GraphExecutionEvent::NodeIssued` per node (see
    /// [`Self::counts_nodes_on_dispatch`]) must gate that dispatch on this
    /// budget: the coordinator counts those events against the budget's bound
    /// and freezes its send mirror there, so an uncapped issue stream records
    /// past the freeze and fails the phase. The stop checker and run-state
    /// mirror stay internal; backends that need them live-gate through the
    /// native chain instead.
    pub fn dispatch_request_budget(
        &self,
    ) -> Option<(GraphRequestBudget, DagChildTruncationLedger)> {
        self.dag_child_stop.as_ref().and_then(|stop| {
            stop.request_budget
                .clone()
                .map(|budget| (budget, stop.truncations.clone()))
        })
    }
}

/// One phase-local whole-trace backend returned by an injected implementation.
pub struct PreparedGraphPhaseBackend {
    /// Actual successfully prepared placement width.
    pub allocation: crate::graph::placement::PreparedGraphAllocation,
    pub placement: Rc<dyn TracePlacement>,
    pub requires_node_records: bool,
}

impl PreparedGraphPhaseBackend {
    /// The construction seam for out-of-crate backend factories.
    pub fn new(
        allocation: crate::graph::placement::PreparedGraphAllocation,
        placement: Rc<dyn TracePlacement>,
        requires_node_records: bool,
    ) -> Self {
        Self {
            allocation,
            placement,
            requires_node_records,
        }
    }
}

/// Authority for selecting a run's worker-group partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPartitionAuthority {
    /// Native process roles obtain their identity from controller-set environment.
    NativeEnvironment,
    /// Hosted preparation resolved one group; ambient identity cannot partition it.
    PreparedSingleGroup,
}

impl GraphPartitionAuthority {
    fn resolve(self) -> Option<ModuloWorkerGroupPartition> {
        match self {
            Self::NativeEnvironment => ModuloWorkerGroupPartition::from_env(),
            Self::PreparedSingleGroup => None,
        }
    }
}

/// Backend construction seam beneath the one shared graph phase driver.
pub trait GraphPhaseBackendFactory {
    fn prepare_backend(&self, config: GraphPhaseBackendConfig)
    -> Result<PreparedGraphPhaseBackend>;

    /// Select partition authority once, before numbering or preparing any phase.
    fn partition_authority(&self) -> GraphPartitionAuthority {
        GraphPartitionAuthority::NativeEnvironment
    }

    /// The phase's lazily planned trace source, when its input carries a recipe
    /// instead of lowered programs.
    ///
    /// A source that lowers every root up front has no use for this. A
    /// duration-bounded `generated_agent` stream does: its tree count is not
    /// known until the clock says the run is over, so the phase runtime cannot
    /// build its source from `GraphInputBundle.programs`.
    fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>> {
        None
    }

    /// The run's AgentPerf v2 loop plan, when its scenario lays lanes out on a
    /// loop. The synthetic warmup primes the lanes and profiling replays them
    /// instead of drawing roots from the corpus; see `loop_replay`.
    fn loop_plan(&self) -> Option<Arc<crate::graph::loop_plan::GraphLoopPlan>> {
        None
    }

    /// The run's authored-origin map, one entry per executed phase: `None`
    /// marks a lowering-synthesized phase (the loop's primer-only WARMUP),
    /// which exports no authored identity. Empty means every phase is
    /// authored in execution order.
    fn authored_phase_indices(&self) -> &[Option<usize>] {
        &[]
    }
}

/// Terminal totals for measured (non-warmup) traces.
///
/// The shared workload report counts warmup traces too, and a replay run's
/// timing-only warmup completes traces without tool work, so neither its
/// `completed` nor its `failed` count can distinguish "every measured
/// trial failed trial-locally" from partial containment. These totals
/// can: they count only traces whose completion produces measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphMeasuredTraceTotals {
    /// Non-warmup traces that completed.
    pub completed: u64,
    /// Non-warmup traces that failed trial-locally (tool-environment
    /// start/exec). Run-unexpected failures fail the run through the phase
    /// failure record before these totals are consulted.
    pub trial_local_failed: u64,
}

impl GraphMeasuredTraceCells {
    fn snapshot(&self) -> GraphMeasuredTraceTotals {
        GraphMeasuredTraceTotals {
            completed: self.completed.get(),
            trial_local_failed: self.trial_local_failed.get(),
        }
    }
}

/// Complete result of one shared graph phase-orchestrator run.
pub struct GraphPhaseRunOutput {
    /// Uniform width across every eagerly prepared phase placement in this group.
    pub allocation: crate::graph::placement::PreparedGraphAllocation,
    pub captured: Vec<CapturedRecord>,
    pub record_trace_ids: BTreeMap<Uuid, String>,
    pub phases: Vec<PhaseStats>,
    pub workload: GraphWorkloadReport,
    /// Terminal totals for measured (non-warmup) traces; the containment
    /// boundary guard reads these.
    pub measured: GraphMeasuredTraceTotals,
    /// DAG branch orchestration counters, present only when at least one
    /// profiling trace emitted a branch tally (DAG-shaped runs).
    pub branch_stats: Option<BranchStats>,
    /// Successful profiling replay facts folded by the controller in event order.
    pub supplement: GraphPhaseSupplement,
}

impl std::fmt::Debug for GraphPhaseRunFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GraphPhaseRunFailure")
            .field("source", &self.source)
            .field("record_count", &self.partial.captured.len())
            .finish_non_exhaustive()
    }
}

struct GraphTerminalPhaseObserver {
    delegate: Rc<dyn PhaseObserver>,
    phase_count: usize,
    terminal: RefCell<BTreeMap<usize, PhaseStats>>,
}

impl GraphTerminalPhaseObserver {
    fn partial_stats(
        &self,
        error: &crate::timing::PhaseOrchestratorError,
        completions: &BTreeMap<usize, Rc<GraphWorkloadCompletion>>,
    ) -> Option<(Vec<PhaseStats>, usize)> {
        let crate::timing::PhaseOrchestratorError::Runner {
            source: crate::timing::PhaseRunError::Execution(_),
            ..
        } = error
        else {
            return None;
        };
        let terminal = self.terminal.borrow();
        let mut stats = Vec::new();
        let mut failed_index = None;
        for (index, completion) in completions {
            if !completion.started.get() {
                continue;
            }
            let snapshot = terminal.get(index)?;
            if !completion.drained.get()
                || completion.forced.get()
                || snapshot.phase_index != *index
                || snapshot.state != crate::timing::PhaseState::Complete
                || snapshot.was_cancelled
                || snapshot.forced_completion
                || !matches!(
                    snapshot.completion_reason,
                    Some(
                        crate::timing::PhaseCompletionReason::Completed
                            | crate::timing::PhaseCompletionReason::Failed
                    )
                )
            {
                return None;
            }
            // The execution owner's authored index identifies the failure, not
            // display-name matching or a lifecycle reason frozen before finalize.
            if completion.execution_failed.get() && failed_index.replace(*index).is_some() {
                return None;
            }
            stats.push(snapshot.clone());
        }
        Some((stats, failed_index?))
    }
}

impl PhaseObserver for GraphTerminalPhaseObserver {
    fn on_phase_start(&self, config: &PhaseConfig, stats: PhaseStats) {
        self.delegate.on_phase_start(config, stats);
    }
    fn on_progress(&self, stats: PhaseStats) {
        self.delegate.on_progress(stats);
    }
    fn on_sending_complete(&self, stats: PhaseStats) {
        self.delegate.on_sending_complete(stats);
    }
    fn on_phase_complete(&self, stats: PhaseStats, branch: Option<PhaseBranchStats>) {
        if stats.phase_index < self.phase_count {
            self.terminal
                .borrow_mut()
                .insert(stats.phase_index, stats.clone());
        }
        self.delegate.on_phase_complete(stats, branch);
    }
    fn on_phases_complete(&self, stats: Vec<PhaseStats>) {
        self.delegate.on_phases_complete(stats);
    }
    fn wants_live_counters(&self) -> bool {
        self.delegate.wants_live_counters()
    }
    fn on_live_counters(&self, index: usize, counters: Arc<PhaseLiveCounters>) {
        self.delegate.on_live_counters(index, counters);
    }
}

/// Controller-owned action performed after a successful terminal trace is folded.
pub type GraphTraceTerminalCallback = Rc<dyn Fn(&TraceTerminalSupplement) -> Result<()>>;

/// Best-effort consumer of each terminal graph node record.
pub type GraphRecordCallback = Rc<dyn Fn(&CapturedRecord, Option<usize>)>;

/// Validate transport-neutral authored graph phase policy.
pub fn validate_graph_phases(phases: &[PhaseSpec]) -> Result<()> {
    ensure!(
        !phases.is_empty(),
        "graph execution requires at least one phase"
    );
    for (phase_index, phase) in phases.iter().enumerate() {
        ensure!(
            matches!(
                phase,
                PhaseSpec::Concurrency { .. }
                    | PhaseSpec::Poisson { .. }
                    | PhaseSpec::NeymanScott { .. }
                    | PhaseSpec::BartlettLewis { .. }
                    | PhaseSpec::Cox { .. }
                    | PhaseSpec::Gamma { .. }
                    | PhaseSpec::Constant { .. }
                    | PhaseSpec::SourcePaced { .. }
                    | PhaseSpec::FixedSchedule { .. }
            ),
            "graph phase {phase_index} must use concurrency, poisson, gamma, constant, \
             source_paced, or fixed_schedule scheduling"
        );
        let common = phase.common();
        ensure!(
            common.requests != Some(0)
                && !common
                    .sessions
                    .is_some_and(|sessions| sessions.count() == Some(0)),
            "graph phase {phase_index} request/session bounds must be positive when configured"
        );
        ensure!(
            phase.concurrency() != Some(0),
            "graph phase {phase_index} concurrency must be positive when configured"
        );
        ensure!(
            common.prefill_concurrency != Some(0),
            "graph phase {phase_index} prefill_concurrency must be positive when configured"
        );
        if let (Some(prefill), Some(concurrency)) =
            (common.prefill_concurrency, phase.concurrency())
        {
            ensure!(
                prefill <= concurrency,
                "graph phase {phase_index} prefill_concurrency must be <= concurrency"
            );
        }
        if let Some(duration) = common.duration {
            seconds_to_u64_ns(duration)
                .with_context(|| format!("validating graph phase {phase_index} duration"))?;
            ensure!(duration > 0.0, "graph phase duration must be positive");
        }
        match phase {
            PhaseSpec::NeymanScott {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => aiperf_core::config::model::phase::validate_neyman_scott_parameters(
                *rate,
                *cluster_size,
                *cluster_span,
            )
            .map_err(anyhow::Error::msg)?,
            PhaseSpec::BartlettLewis {
                rate,
                cluster_size,
                cluster_span,
                ..
            } => aiperf_core::config::model::phase::validate_bartlett_lewis_parameters(
                *rate,
                *cluster_size,
                *cluster_span,
            )
            .map_err(anyhow::Error::msg)?,
            PhaseSpec::Cox {
                rate,
                intensity_shape,
                intensity_interval,
                ..
            } => aiperf_core::config::model::phase::validate_cox_parameters(
                *rate,
                *intensity_shape,
                *intensity_interval,
            )
            .map_err(anyhow::Error::msg)?,
            PhaseSpec::Poisson { rate, .. } | PhaseSpec::Constant { rate, .. } => ensure!(
                rate.is_finite() && *rate > 0.0,
                "graph phase {phase_index} rate must be finite and positive"
            ),
            PhaseSpec::Gamma {
                rate, smoothness, ..
            } => {
                ensure!(
                    rate.is_finite() && *rate > 0.0,
                    "graph phase {phase_index} rate must be finite and positive"
                );
                ensure!(
                    smoothness.is_none_or(|value| value.is_finite() && value > 0.0),
                    "graph phase {phase_index} gamma smoothness must be finite and positive"
                );
            }
            PhaseSpec::Concurrency { .. } => {}
            // A source-paced phase authors no rate for this check to bound.
            PhaseSpec::SourcePaced { .. } => {}
            // A recorded fixed schedule is its own arrival plan. The graph arm
            // anchors each root at its recorded offset, so a rate/ramp would
            // silently compete with the trace; refuse it instead.
            PhaseSpec::FixedSchedule {
                auto_offset,
                start_offset,
                end_offset,
                ..
            } => {
                ensure!(
                    !(*auto_offset && start_offset.is_some()),
                    "graph phase {phase_index} fixed_schedule auto_offset cannot be true when \
                     start_offset is set"
                );
                ensure!(
                    start_offset.is_none() && end_offset.is_none(),
                    "graph phase {phase_index} fixed_schedule start_offset/end_offset trace \
                     filtering is not supported on the graph arm; author the offsets on the \
                     dataset or remove them"
                );
                ensure!(
                    common.concurrency_ramp.is_none()
                        && common.prefill_ramp.is_none()
                        && common.rate_ramp.is_none(),
                    "graph phase {phase_index} fixed_schedule phases own their arrival timing \
                     and do not accept ramps"
                );
            }
            PhaseSpec::UserCentric { .. } | PhaseSpec::AgenticReplay { .. } => {
                bail!("graph phase {phase_index} uses a phase type the graph arm does not support")
            }
        }
        if let Some(cancellation) = common.cancellation {
            ensure!(
                cancellation.rate.is_finite() && (0.0..=100.0).contains(&cancellation.rate),
                "graph phase {phase_index} cancellation.rate must be finite and in 0..=100"
            );
            ensure!(
                cancellation.delay.is_finite() && cancellation.delay >= 0.0,
                "graph phase {phase_index} cancellation.delay must be finite and non-negative"
            );
        }
        if let Some(ramp) = &common.concurrency_ramp {
            ensure!(
                phase.concurrency().is_some(),
                "graph phase {phase_index} concurrency_ramp requires a concurrency target"
            );
            validate_graph_ramp(phase_index, "concurrency_ramp", ramp.duration)?;
        }
        if let Some(ramp) = &common.prefill_ramp {
            ensure!(
                common.prefill_concurrency.is_some(),
                "graph phase {phase_index} prefill_ramp requires prefill_concurrency"
            );
            validate_graph_ramp(phase_index, "prefill_ramp", ramp.duration)?;
        }
        if let Some(ramp) = &common.rate_ramp {
            ensure!(
                phase
                    .request_arrival()
                    .and_then(|(_, rate, _)| rate)
                    .is_some(),
                "graph phase {phase_index} rate_ramp requires a rate-controlled phase"
            );
            validate_graph_ramp(phase_index, "rate_ramp", ramp.duration)?;
        }
        let _ = graph_adaptive_config(phase, "validation", Path::new("."), None)?;
    }
    Ok(())
}

fn validate_graph_ramp(phase_index: usize, name: &str, duration: f64) -> Result<()> {
    ensure!(
        duration.is_finite() && duration > 0.0,
        "graph phase {phase_index} {name}.duration must be finite and positive"
    );
    let _ = seconds_to_u64_ns(duration)?;
    Ok(())
}

/// Give a fully unbound warmup phase a real deadline derived from the run's
/// profiling budget.
///
/// Scenario locks (AgentX lane-prime) author a warmup with no request, session,
/// or duration bound. Without a duration the phase lifecycle's `time_left_ns`
/// returns `None` for both the sending and the return wait, so neither
/// `stop_issuing` nor `cancel_inflight` is ever reachable: one slow trajectory
/// instance runs to completion no matter how long it takes, and
/// `--benchmark-duration` bounds only profiling. Bound the warmup by
/// [`unbound_warmup_deadline_sec`] of the profiling budget and, absent an
/// authored grace, cancel in flight at that deadline instead of waiting forever.
///
/// The budget is the shortest duration authored across the non-excluded phases so
/// a sweep's warmup cannot be sized off a long phase and then dominate a short
/// one.
///
/// A warmup carrying `warmup_requests_per_lane` is already bounded: its
/// pressure loop ends when every lane has spent its quota. The AgentX 1.1 oracle
/// stops that warmup by request count and its own barrier grace, never by a
/// duration (its timing configuration and phase runner). Injecting the
/// profiling-derived deadline here would truncate the quota and, absent an
/// explicit grace, cancel its in-flight primes.
fn bound_unbound_warmup_phases(phases: &[PhaseSpec], configs: &mut [PhaseConfig]) -> Result<()> {
    let Some(budget) = phases
        .iter()
        .filter(|phase| !phase.common().exclude_from_results)
        .filter_map(|phase| phase.common().duration)
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .min_by(f64::total_cmp)
    else {
        return Ok(());
    };
    let deadline_ns = seconds_to_ns(unbound_warmup_deadline_sec(budget))?;
    for (spec, config) in phases.iter().zip(configs.iter_mut()) {
        let common = spec.common();
        if config.kind != PhaseKind::Warmup
            || config.stop.expected_duration_ns.is_some()
            || config.stop.total_expected_requests.is_some()
            || config.stop.expected_num_sessions.is_some()
            || common.sessions_from_dataset
            || common.sessions.is_some_and(PhaseSessions::is_all)
            || common.agentic_cache_warmup_duration.is_some()
            || common.warmup_requests_per_lane.is_some()
        {
            continue;
        }
        config.stop.expected_duration_ns = Some(deadline_ns);
        if common.grace_period.is_none() {
            config.grace_period = GracePeriod::Finite(0);
        }
        config.validate()?;
    }
    Ok(())
}

struct GraphTracePhaseProgress {
    planned_nodes: usize,
    expected_nodes: usize,
    returned_nodes: usize,
    execution_done: bool,
    first_token_uuids: HashSet<Uuid>,
    returned_uuids: HashSet<Uuid>,
    finished_first_tokens: HashMap<Uuid, bool>,
    reported_first_tokens: HashMap<Uuid, bool>,
}

/// Duration-bounded cache-pressure warmup recycle controller.
///
/// The issue decision — which template each lane draws, priming versus a primed
/// conversation's remainder, quota accounting, and whether a lane issues
/// anything else — is
/// [`crate::graph::phase::pressure::PressureLaneDriver`]. This type
/// owns only the live binding: spawning a lane task, executing each dispatched
/// program on the placement, sleeping error backoffs on the injected clock,
/// latching external cancellation, and holding each trace's report receipt.
struct GraphPressureRecycle {
    /// The prepared pressure decision inputs the lane drivers consume.
    prepared: PreparedPressureRecycle,
    clock: Rc<dyn Clock>,
    placement: Rc<dyn TracePlacement>,
    progress: Rc<GraphPhaseProgress>,
    cancelled: Rc<Cell<bool>>,
    cancel_notify: Rc<Notify>,
    /// Number of pass-0 lanes launched; zero before execution.
    pressure_lane_count: Cell<u64>,
    /// Issuance may be aborted before its done-channel wait completes.
    lane_tasks: RefCell<tokio::task::JoinSet<()>>,
    /// Accepted trace identities survive aborting their lane waiters. Native
    /// placement owns the real tasks; this is only their final receipt census.
    trace_reports: Rc<RefCell<BTreeMap<String, Result<TraceCompletion, TraceError>>>>,
}

impl GraphPressureRecycle {
    /// Latch external cancellation for issue stop and drain teardown.
    fn cancel(&self) {
        if !self.cancelled.replace(true) {
            self.cancel_notify.notify_waiters();
        }
    }

    fn abort_lanes(&self) {
        self.cancel();
        self.lane_tasks.borrow_mut().abort_all();
    }

    async fn stop_and_join_lanes(&self) -> Result<(), PhaseExecutionError> {
        self.cancel();
        let mut tasks = std::mem::take(&mut *self.lane_tasks.borrow_mut());
        let mut errors = Vec::new();
        while let Some(result) = tasks.join_next().await {
            if let Err(error) = result
                && !error.is_cancelled()
            {
                errors.push("graph pressure lane task panicked".to_owned());
            }
        }
        let reports = std::mem::take(&mut *self.trace_reports.borrow_mut());
        for (trace_id, execution) in reports {
            let finalized = self
                .placement
                .finish_trace_reports(&trace_id, execution)
                .await;
            if let Some(error) = finalized.finalization_error() {
                errors.push(format!(
                    "graph pressure trace {trace_id:?} operation={:?}; report/retirement finalization failed: {error}",
                    finalized.execution,
                ));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(PhaseExecutionError::new(errors.join("; ")))
        }
    }

    /// Drive the pressure recycle to its duration budget, then return so the
    /// phase lifecycle drains the last per-lane instances for the handoff.
    async fn run(&self) {
        let lanes = match plan_pressure_lanes(&self.prepared) {
            Ok(Some(lanes)) => lanes,
            Ok(None) => return,
            Err(PressureLanePlanFault::LaneCount) => {
                self.progress
                    .failures
                    .record("graph pressure lane count exceeds u64");
                self.cancel();
                return;
            }
            Err(PressureLanePlanFault::Identity(error)) => {
                self.progress
                    .failures
                    .record(format!("graph pressure identity setup failed: {error}"));
                self.cancel();
                return;
            }
        };
        self.progress.lanes.set_corpus_cursor(lanes.corpus_cursor);
        self.pressure_lane_count
            .set(u64::try_from(lanes.drivers.len()).unwrap_or(u64::MAX));
        if lanes.drivers.is_empty() {
            return;
        }
        // The injected Clock keeps the deadline valid under simulation.
        let deadline_ns = self
            .clock
            .now_ns()
            .saturating_add(self.prepared.duration_ns);
        // Lane-completion barrier only: each lane sends exactly once, so the
        // channel is bounded at the lane count and can never block or grow.
        let (done_tx, mut done_rx) = mpsc::channel::<()>(lanes.drivers.len());
        for mut driver in lanes.drivers {
            let clock = self.clock.clone();
            let placement = self.placement.clone();
            let progress = self.progress.clone();
            let cancelled = self.cancelled.clone();
            let cancel_notify = self.cancel_notify.clone();

            let trace_reports = self.trace_reports.clone();
            let done_tx = done_tx.clone();
            self.lane_tasks.borrow_mut().spawn_local(async move {
                let lane = driver.lane();
                loop {
                    let step = match driver.next_step(cancelled.get()) {
                        Ok(step) => step,
                        Err(fault) => {
                            match fault {
                                PressureLaneFault::InstanceOrdinal(error) => {
                                    tracing::error!(
                                        %error,
                                        "graph pressure lane cannot mint a trace instance ordinal"
                                    );
                                }
                                PressureLaneFault::Identity(error) => {
                                    progress.failures.record(format!(
                                        "graph pressure identity admission failed: {error}"
                                    ));
                                    cancelled.set(true);
                                    cancel_notify.notify_waiters();
                                }
                                PressureLaneFault::GenerationOverflow => {
                                    progress
                                        .failures
                                        .record("graph pressure lane generation exceeds u64");
                                    cancelled.set(true);
                                    cancel_notify.notify_waiters();
                                }
                            }
                            break;
                        }
                    };
                    match step {
                        PressureLaneStep::Finished => break,
                        PressureLaneStep::Retry => {
                            progress.lanes.set_corpus_cursor(driver.corpus_cursor());
                        }
                        PressureLaneStep::Dispatch(dispatch) => {
                            progress.lanes.set_corpus_cursor(driver.corpus_cursor());
                            // Register BEFORE dispatch so the instance's terminal
                            // node returns attribute to this lane; re-registering
                            // the lane on recycle overwrites its identity while
                            // leaving completed instance rows intact.
                            progress
                                .lanes
                                .register_lane(lane, dispatch.identity.clone());
                            let dispatched_node_count =
                                dispatch.program.profiling.graph.llm_node_count();
                            let issued_requests = dispatch.program.driver.request_limit().map_or(
                                dispatched_node_count,
                                |limit| {
                                    usize::try_from(limit)
                                        .unwrap_or(usize::MAX)
                                        .min(dispatched_node_count)
                                },
                            ) as u64;
                            progress.admit(&TraceAdmissionInfo {
                                trace_id: dispatch.identity.instance_id.clone(),
                                node_count: dispatched_node_count,
                                arrival_ns: clock.now_ns(),
                            });
                            let trace_id = dispatch.program.profiling.trace.id.clone();
                            trace_reports.borrow_mut().insert(
                                trace_id.clone(),
                                Err(TraceError::Cancelled(
                                    "graph pressure execution waiter ended before delivery".into(),
                                )),
                            );
                            let result = placement.execute_trace(dispatch.program, None).await;
                            trace_reports.borrow_mut().insert(trace_id, result.clone());
                            // The receipt can precede every record-drain return.
                            // Debit the bounded request set the engine dispatched,
                            // never the asynchronously populated lane ledger.
                            // A drain-cancel return ends the lane (a fresh
                            // instance would be rejected instantly); consecutive
                            // non-cancel errors back off exponentially so a
                            // deterministically failing server cannot hot-spin
                            // adapter builds for the whole duration.
                            let returned_kind = match &result {
                                Ok(_) => PressureLaneReturn::Completed,
                                Err(TraceError::Cancelled(_)) => PressureLaneReturn::Cancelled,
                                Err(_) => PressureLaneReturn::Failed,
                            };
                            let outcome = driver.observe_result(
                                returned_kind,
                                issued_requests,
                                clock.now_ns(),
                                deadline_ns,
                                cancelled.get(),
                            );
                            progress.lanes.set_corpus_cursor(driver.corpus_cursor());
                            if outcome.finished {
                                break;
                            }
                            if let Some(delay_ns) = outcome.backoff_ns {
                                let stopped = cancel_notify.notified();
                                tokio::pin!(stopped);
                                stopped.as_mut().enable();
                                if cancelled.get() {
                                    break;
                                }
                                tokio::select! {
                                    biased;
                                    () = &mut stopped => break,
                                    () = clock.clone().sleep(delay_ns) => {}
                                }
                                if driver.should_stop_after_backoff(
                                    clock.now_ns(),
                                    deadline_ns,
                                    cancelled.get(),
                                ) {
                                    break;
                                }
                                progress.lanes.set_corpus_cursor(driver.corpus_cursor());
                            }
                        }
                    }
                }
                let _ = done_tx.send(()).await;
            });
        }
        drop(done_tx);
        while done_rx.recv().await.is_some() {}
        self.progress.sink.mark_all_sent();
    }
}

trait GraphPhaseProgressSink {
    fn record_graph_node_sent(&self, sent: PhaseSend) -> Result<(), String>;
    fn record_session_terminal(&self, cancelled: bool);
    fn begin_branch_work(&self);
    fn finish_branch_work(&self) -> Result<(), String>;
    fn record_first_token(&self);
    fn record_returned(&self, returned: PhaseReturn);
    fn mark_all_sent(&self);
}

impl GraphPhaseProgressSink for PhaseContext {
    fn record_graph_node_sent(&self, sent: PhaseSend) -> Result<(), String> {
        PhaseContext::record_graph_node_sent(self, sent)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    fn record_session_terminal(&self, cancelled: bool) {
        PhaseContext::record_session_terminal(self, cancelled);
    }

    fn begin_branch_work(&self) {
        PhaseContext::begin_branch_work(self);
    }

    fn finish_branch_work(&self) -> Result<(), String> {
        PhaseContext::finish_branch_work(self)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    fn record_returned(&self, returned: PhaseReturn) {
        PhaseContext::record_returned(self, returned);
    }

    fn record_first_token(&self) {
        PhaseContext::record_first_token(self);
    }

    fn mark_all_sent(&self) {
        PhaseContext::close_graph_admissions(self);
    }
}

struct GraphPhaseProgress {
    sink: Rc<dyn GraphPhaseProgressSink>,
    failures: Rc<GraphPhaseFailures>,
    traces: RefCell<HashMap<String, GraphTracePhaseProgress>>,
    outcome: Rc<RefCell<GraphWorkloadReport>>,
    /// Run-scoped measured-trace totals shared by every phase; only
    /// non-warmup terminal results update them.
    measured: Rc<GraphMeasuredTraceCells>,
    /// Per-lane live-instance and executed-node state for handoff.
    lanes: Rc<GraphLaneLedger>,
    /// Whether this phase is the WARMUP phase, gating warmup-failure accounting.
    is_warmup: bool,
    /// Run-scoped warmup trace failures that abort before profiling.
    warmup_failed_trace_ids: Rc<RefCell<Vec<String>>>,
    /// Traces a stop condition truncated mid-chain; their node-record count is
    /// legitimately short of the batch reserved at admission.
    dag_child_truncations: DagChildTruncationLedger,
    /// Run-scoped sum of per-trace DAG branch tallies. `None` until the first
    /// profiling trace emits one (DAG-shaped runs only). Request-free
    /// orchestrator counters stay distinct from workload trace totals at fold.
    branch_tally: Rc<RefCell<Option<BranchStats>>>,
    /// The loop lane driver observing node returns for slice completion.
    loop_replay: Option<LoopDriver>,
}

impl GraphPhaseProgress {
    /// Route this phase's node returns to the loop lane driver.
    fn with_loop_replay(mut self, loop_replay: Option<LoopDriver>) -> Self {
        self.loop_replay = loop_replay;
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        sink: Rc<dyn GraphPhaseProgressSink>,
        failures: Rc<GraphPhaseFailures>,
        outcome: Rc<RefCell<GraphWorkloadReport>>,
        measured: Rc<GraphMeasuredTraceCells>,
        lanes: Rc<GraphLaneLedger>,
        is_warmup: bool,
        warmup_failed_trace_ids: Rc<RefCell<Vec<String>>>,
        dag_child_truncations: DagChildTruncationLedger,
        branch_tally: Rc<RefCell<Option<BranchStats>>>,
    ) -> Self {
        Self {
            sink,
            failures,
            traces: RefCell::new(HashMap::new()),
            outcome,
            measured,
            lanes,
            is_warmup,
            warmup_failed_trace_ids,
            dag_child_truncations,
            branch_tally,
            loop_replay: None,
        }
    }

    /// Record a non-cancelled node return at this instance's resume frontier.
    fn observe_lane_return(&self, instance_id: &str, node_id: &str) {
        self.lanes.observe_return(instance_id, node_id);
    }

    /// Record each non-cancelled warmup failure once.
    fn note_warmup_failure(&self, trace_id: &str) {
        if !self.is_warmup {
            return;
        }
        let mut ledger = self.warmup_failed_trace_ids.borrow_mut();
        if !ledger.iter().any(|existing| existing == trace_id) {
            ledger.push(trace_id.to_owned());
        }
    }

    fn admit(&self, info: &TraceAdmissionInfo) {
        // Timing-warmup traces never enter the admission ledger, matching
        // `finished`, `record`, `first_token` and `complete`. Taking the lease
        // for one would strand it: `complete` returns before releasing it, so
        // `pending_branch_work` would never drain.
        if Self::is_timing_warmup_trace_id(&info.trace_id) {
            return;
        }
        if info.node_count == 0 {
            self.failures.record(format!(
                "graph trace {:?} contains no dispatchable nodes",
                info.trace_id
            ));
            return;
        }
        if self.traces.borrow().contains_key(&info.trace_id) {
            self.failures.record(format!(
                "graph trace {:?} was admitted more than once",
                info.trace_id
            ));
            return;
        }
        // Sending is counted per issued wire request, never from the trace's
        // planned node count: a duration- or session-bounded phase admits
        // traces it will not finish, and booking the plan at admission reported
        // the whole planned workload as sent. `expected_nodes` therefore starts
        // at zero and grows in `issued()`, so a trace's shortfall is always an
        // issued request that did not return — a genuine dropped record — never
        // a branch the cutoff skipped.
        self.sink.begin_branch_work();
        self.traces.borrow_mut().insert(
            info.trace_id.clone(),
            GraphTracePhaseProgress {
                planned_nodes: info.node_count,
                expected_nodes: 0,
                returned_nodes: 0,
                execution_done: false,
                first_token_uuids: HashSet::new(),
                returned_uuids: HashSet::new(),
                finished_first_tokens: HashMap::new(),
                reported_first_tokens: HashMap::new(),
            },
        );
        let mut outcome = self.outcome.borrow_mut();
        outcome.admitted = outcome.admitted.saturating_add(1);
    }

    /// Timing-warmup traces never enter the admission ledger: they run ahead
    /// of their admitted profiling trace and are excluded from measured
    /// metrics (see `crate::graph::policy::is_timing_warmup_trace`).
    fn is_timing_warmup_trace_id(trace_id: &str) -> bool {
        crate::graph::policy::is_timing_warmup_trace(trace_id)
    }

    fn issued(&self, trace_id: &str) {
        if Self::is_timing_warmup_trace_id(trace_id) {
            return;
        }
        let sent = {
            let mut traces = self.traces.borrow_mut();
            let Some(trace) = traces.get_mut(trace_id) else {
                self.failures.record(format!(
                    "graph trace {trace_id:?} issued a node before admission or after completion"
                ));
                return;
            };
            let sent = if trace.expected_nodes == 0 {
                PhaseSend::single_turn_session()
            } else {
                PhaseSend::dag_child()
            };
            trace.expected_nodes = trace.expected_nodes.saturating_add(1);
            sent
        };
        if let Err(error) = self.sink.record_graph_node_sent(sent) {
            self.failures.record(format!(
                "recording graph trace {trace_id:?} issued node: {error}"
            ));
        }
    }

    fn finished(&self, trace_id: &str, finished: &crate::graph::events::GraphNodeFinished) -> bool {
        if Self::is_timing_warmup_trace_id(trace_id) {
            return false;
        }
        let (completes_session, released_at_first_token, execution_done) = {
            let mut traces = self.traces.borrow_mut();
            let Some(trace) = traces.get_mut(trace_id) else {
                self.failures.record(format!(
                    "graph trace {trace_id:?} finished a node before admission or after completion"
                ));
                return false;
            };
            if trace.returned_uuids.contains(&finished.uuid) {
                self.failures.record(format!(
                    "graph trace {trace_id:?} emitted duplicate operation terminal for request {}",
                    finished.uuid
                ));
                return false;
            }
            if trace.returned_nodes >= trace.expected_nodes {
                self.failures.record(format!(
                    "graph trace {trace_id:?} emitted more than {} node terminals",
                    trace.expected_nodes
                ));
                return false;
            }
            let released_at_first_token = trace.first_token_uuids.contains(&finished.uuid);
            // Missing scalar authority is not proof that no token arrived.
            // Live first-token membership still owns prefill release; complete
            // operation/record observations retain their strict validation.
            if let Some(observed_first_token) = finished.observed_first_token() {
                if released_at_first_token != observed_first_token {
                    self.failures.record(format!("graph trace {trace_id:?} request {} first-token event/record mismatch: event={released_at_first_token} record={observed_first_token}", finished.uuid));
                }
                if let Some(reported) = trace.reported_first_tokens.get(&finished.uuid)
                    && *reported != observed_first_token
                {
                    self.failures.record(format!(
                        "graph trace {trace_id:?} request {} operation/report first-token mismatch",
                        finished.uuid
                    ));
                }
                trace
                    .finished_first_tokens
                    .insert(finished.uuid, observed_first_token);
            }
            trace.returned_uuids.insert(finished.uuid);
            trace.returned_nodes += 1;
            (
                // The session terminal is booked once, in `complete()`.
                // Booking it here would fire on every catch-up of returns to
                // issues — `expected_nodes` grows per issue, so a chain A->B
                // would close the session twice.
                false,
                released_at_first_token,
                trace.execution_done,
            )
        };
        if finished.is_errored() && !finished.is_warmup_overflow() {
            self.note_warmup_failure(trace_id);
        }
        // Forced trace cancellation may already have returned its remaining
        // slots. Retain late original facts for evidence, never return twice.
        if !execution_done {
            self.sink.record_returned(PhaseReturn {
                completes_session,
                cancelled: finished.is_cancelled(),
                errored: finished.is_errored(),
                releases_prefill: !released_at_first_token,
            });
        }
        !execution_done
    }

    fn record(&self, trace_id: &str, record: &CapturedRecord) -> bool {
        if Self::is_timing_warmup_trace_id(trace_id) {
            return false;
        }
        let mut traces = self.traces.borrow_mut();
        let Some(trace) = traces.get_mut(trace_id) else {
            self.failures.record(format!("graph trace {trace_id:?} emitted a node record before admission or after completion"));
            return false;
        };
        if trace.reported_first_tokens.contains_key(&record.uuid) {
            self.failures.record(format!(
                "graph trace {trace_id:?} emitted duplicate terminal record for request {}",
                record.uuid
            ));
            return false;
        }
        if trace.reported_first_tokens.len() >= trace.expected_nodes {
            self.failures.record(format!(
                "graph trace {trace_id:?} emitted more than {} node records",
                trace.expected_nodes
            ));
            return false;
        }
        let reported_first_token = record.ingest.first_token_ns.is_some();
        match trace.finished_first_tokens.get(&record.uuid) {
            Some(observed) if *observed != reported_first_token => {
                self.failures.record(format!(
                    "graph trace {trace_id:?} request {} operation/report first-token mismatch",
                    record.uuid
                ));
            }
            None => {
                let observed = trace.first_token_uuids.contains(&record.uuid);
                if observed != reported_first_token {
                    self.failures.record(format!("graph trace {trace_id:?} request {} first-token event/record mismatch: event={observed} record={reported_first_token}", record.uuid));
                }
            }
            Some(_) => {}
        }
        trace
            .reported_first_tokens
            .insert(record.uuid, reported_first_token);
        // Reporting validates evidence only. Operation capacity, adaptive feed
        // and warmup returns have already been handled by NodeFinished.
        true
    }

    fn first_token(&self, trace_id: &str, uuid: Uuid) {
        if Self::is_timing_warmup_trace_id(trace_id) {
            return;
        }
        let mut traces = self.traces.borrow_mut();
        let Some(trace) = traces.get_mut(trace_id) else {
            self.failures.record(format!(
                "graph trace {trace_id:?} emitted a first token before admission or after completion"
            ));
            return;
        };
        if trace.returned_uuids.contains(&uuid) {
            self.failures.record(format!(
                "graph trace {trace_id:?} emitted first-token event after terminal record for request {uuid}"
            ));
            return;
        }
        if trace.first_token_uuids.contains(&uuid) {
            self.failures.record(format!(
                "graph trace {trace_id:?} emitted duplicate first-token event for request {uuid}"
            ));
            return;
        }
        if trace.first_token_uuids.len() >= trace.expected_nodes {
            self.failures.record(format!(
                "graph trace {trace_id:?} emitted more than {} first-token events",
                trace.expected_nodes
            ));
            return;
        }
        trace.first_token_uuids.insert(uuid);
        if !trace.execution_done {
            self.sink.record_first_token();
        }
    }

    /// Mark every still-executing trace as truncated by the sending cutoff.
    ///
    /// The proactive deadline truncation bypasses the per-node stop checker, so
    /// the ledger that normally records a refused dispatch must be updated
    /// here; otherwise the trace ends `Ok` with a short node count and the
    /// phase reports it as an accounting failure. Completed traces already
    /// consumed their mark, so only the still-executing ones are noted.
    fn note_sending_cutoff_truncations(&self) {
        for (trace_id, trace) in self.traces.borrow().iter() {
            if !trace.execution_done {
                self.dag_child_truncations.note(trace_id);
            }
        }
    }

    /// Account execution once while retaining identity for pending reports.
    fn complete(
        &self,
        trace_id: &str,
        node_count: usize,
        requires_node_records: bool,
        result: &Result<TraceCompletion, TraceError>,
    ) {
        if Self::is_timing_warmup_trace_id(trace_id) {
            return;
        }
        let Some(mut trace) = self.traces.borrow_mut().remove(trace_id) else {
            self.failures.record(format!(
                "graph trace {trace_id:?} completed before admission or more than once"
            ));
            return;
        };
        if trace.execution_done {
            self.traces.borrow_mut().insert(trace_id.to_owned(), trace);
            self.failures.record(format!(
                "graph trace {trace_id:?} completed execution more than once"
            ));
            return;
        }
        trace.execution_done = true;
        if trace.planned_nodes != node_count {
            self.failures.record(format!(
                "graph trace {trace_id:?} completed with {node_count} nodes after planning {}",
                trace.planned_nodes
            ));
        }
        let missing = trace.expected_nodes.saturating_sub(trace.returned_nodes);
        let orphan_first_tokens = trace
            .first_token_uuids
            .difference(&trace.returned_uuids)
            .count();
        if orphan_first_tokens > missing {
            self.failures.record(format!(
                "graph trace {trace_id:?} has {orphan_first_tokens} first-token events without terminals but only {missing} missing terminal records"
            ));
        }
        let first_tokens_without_terminals = orphan_first_tokens.min(missing);
        let (cancelled, mut errored) = match result {
            Ok(_) => (false, false),
            Err(TraceError::Cancelled(_)) => (true, false),
            Err(_) => (false, true),
        };
        // Sending is counted per issued request, so `missing` is always an
        // issued request that did not return — never a branch a stop condition
        // skipped, because a skipped branch was never issued. A truncation mark
        // therefore cannot excuse a shortfall, and nothing here reads the
        // ledger; the stop policies still write it as the record of why a trace
        // stopped, which stays available for diagnostics.
        if result.is_ok()
            && missing > 0
            && requires_node_records
            && !result
                .as_ref()
                .is_ok_and(|completion| completion.is_completed_by_node())
        {
            errored = true;
            self.failures.record(format!(
                "graph trace {trace_id:?} completed successfully without {missing} accounted node records"
            ));
        }
        // Sending is counted per issued request, so `missing` is always an
        // issued request that did not return — never a branch the cutoff
        // skipped. It stays in the completed population and keeps its errored
        // handling; only a real cancellation books as a cancellation.
        for index in 0..missing {
            self.sink.record_returned(PhaseReturn {
                completes_session: false,
                cancelled,
                errored,
                releases_prefill: index >= first_tokens_without_terminals,
            });
        }
        if let Err(error) = result
            && !cancelled
        {
            // Trial-local failures (tool-environment start/exec) fail only
            // their own trace: they never trip the run-fatal latch, and the
            // phase completes with both denominators reported. Integrity
            // failures still latch. They are still run-log visible with their
            // bounded cause — a run whose every trial fails at container
            // start must be diagnosable from its log alone.
            if error.is_attempt_local() {
                tracing::warn!(
                    %trace_id,
                    error_kind = error.kind(),
                    %error,
                    "graph trace failed attempt-locally"
                );
            } else {
                self.failures
                    .record(format!("graph trace {trace_id:?} failed: {error}"));
            }
            // A WARMUP trace that aborts (fail-fast node policy) rather than
            // completing with an errored record still counts as a terminal
            // warmup failure for the pre-profiling abort gate.
            self.note_warmup_failure(trace_id);
        }
        // The one place a graph session terminal is booked. `complete()` runs
        // exactly once per admitted trace, so this cannot double-count, and no
        // return carries `completes_session` itself.
        if trace.expected_nodes > 0 {
            self.sink.record_session_terminal(cancelled);
        }
        if let Err(error) = self.sink.finish_branch_work() {
            self.failures.record(format!(
                "finishing graph trace {trace_id:?} branch work: {error}"
            ));
        }
        // Warmup traces are timing-only: their completion produces no
        // measurements, so they never count toward the run's containment
        // boundary either way.
        if !self.is_warmup {
            match result {
                Ok(_) => self
                    .measured
                    .completed
                    .set(self.measured.completed.get() + 1),
                Err(error) if error.is_attempt_local() => self
                    .measured
                    .trial_local_failed
                    .set(self.measured.trial_local_failed.get() + 1),
                Err(_) => {}
            }
        }
        let mut outcome = self.outcome.borrow_mut();
        match result {
            Ok(_) => outcome.completed = outcome.completed.saturating_add(1),
            Err(TraceError::Cancelled(_)) => {
                outcome.cancelled = outcome.cancelled.saturating_add(1);
            }
            Err(_) => outcome.failed = outcome.failed.saturating_add(1),
        }
        outcome.traces.push(GraphTraceRunResult {
            trace_id: trace_id.to_owned(),
            result: result.clone(),
        });
        drop(outcome);
        self.traces.borrow_mut().insert(trace_id.to_owned(), trace);
    }

    fn complete_reports(&self, trace_id: &str, node_count: usize, requires_node_records: bool) {
        if Self::is_timing_warmup_trace_id(trace_id) {
            return;
        }
        let Some(trace) = self.traces.borrow_mut().remove(trace_id) else {
            self.failures.record(format!(
                "graph trace {trace_id:?} completed reports before admission or more than once"
            ));
            return;
        };
        if !trace.execution_done || trace.planned_nodes != node_count {
            self.failures.record(format!(
                "graph trace {trace_id:?} completed reports without matching execution completion"
            ));
        }
        if requires_node_records {
            for uuid in &trace.returned_uuids {
                if !trace.reported_first_tokens.contains_key(uuid) {
                    self.failures.record(format!("graph trace {trace_id:?} request {uuid} completed without its terminal report"));
                }
            }
            for uuid in trace.reported_first_tokens.keys() {
                if !trace.returned_uuids.contains(uuid) {
                    self.failures.record(format!("graph trace {trace_id:?} request {uuid} reported without its operation terminal"));
                }
            }
        }
    }
}

#[derive(Default)]
struct GraphPhaseFailures {
    messages: RefCell<Vec<String>>,
    notify: Notify,
}

impl GraphPhaseFailures {
    fn record(&self, message: impl Into<String>) {
        self.messages.borrow_mut().push(message.into());
        self.notify.notify_waiters();
    }

    fn first(&self) -> Option<String> {
        self.messages.borrow().first().cloned()
    }

    async fn wait(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.first().is_some() {
                return;
            }
            notified.await;
        }
    }
}

struct GraphPhaseWorkloadObserver {
    progress: Rc<GraphPhaseProgress>,
    failures: Rc<GraphPhaseFailures>,
}

impl GraphWorkloadObserver for GraphPhaseWorkloadObserver {
    fn on_trace_admit(&self, info: &TraceAdmissionInfo, _admit_ns: i64) {
        self.progress.admit(info);
    }

    fn on_sending_complete(&self, _at_ns: i64) {
        self.progress.sink.mark_all_sent();
    }

    fn on_trace_complete(&self, result: &GraphTraceRunResult) {
        if let Err(error) = &result.result
            && error.is_run_unexpected()
        {
            self.failures
                .record(format!("graph trace {:?} failed: {error}", result.trace_id));
        }
    }
}

#[derive(Default)]
struct GraphRecordDrainStop {
    stopped: Cell<bool>,
    notify: Notify,
}

impl GraphRecordDrainStop {
    fn stop(&self) {
        if !self.stopped.replace(true) {
            self.notify.notify_waiters();
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RequiredGraphHandoff {
    LaneFrontier,
    CorpusCursor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DrainRequirement {
    None,
    Barrier,
    Payload(RequiredGraphHandoff),
    PayloadAndBarrier(RequiredGraphHandoff),
}

fn graph_drain_requirement(
    prepared: &PreparedGraphPhase,
    ordinary_full_pass_warmups: &HashSet<usize>,
) -> DrainRequirement {
    let payload = if prepared.pressure.is_some() {
        Some(RequiredGraphHandoff::LaneFrontier)
    } else if ordinary_full_pass_warmups.contains(&prepared.phase_identity.phase_index) {
        Some(RequiredGraphHandoff::CorpusCursor)
    } else {
        None
    };
    match (payload, prepared.is_warmup || prepared.adaptive.is_some()) {
        (None, false) => DrainRequirement::None,
        (None, true) => DrainRequirement::Barrier,
        (Some(kind), false) => DrainRequirement::Payload(kind),
        (Some(kind), true) => DrainRequirement::PayloadAndBarrier(kind),
    }
}

fn bind_required_graph_handoffs(
    prepared: &mut [PreparedGraphPhase],
    ordinary_full_pass_warmups: &HashSet<usize>,
) -> Result<()> {
    let mut pending = None;
    for phase in prepared {
        if !phase.is_warmup {
            phase.required_handoff = pending.take();
        }
        if let DrainRequirement::Payload(kind) | DrainRequirement::PayloadAndBarrier(kind) =
            graph_drain_requirement(phase, ordinary_full_pass_warmups)
        {
            ensure!(
                pending.is_none(),
                "graph phase {} would replace an unconsumed warmup handoff",
                phase.phase_identity.phase_index
            );
            pending = Some(kind);
        }
    }
    Ok(())
}

struct GraphPhaseExecution {
    phase_identity: PhaseIdentity,
    clock: Rc<dyn Clock>,
    context: PhaseContext,
    workload: Rc<GraphWorkload>,
    placement: Rc<ObservedRunnerGraphPlacement>,
    session_slots: Option<Rc<SlotPool>>,
    prefill_initial: Option<usize>,
    adaptive_control_variable: Option<AdaptiveControlVariable>,
    controller: Rc<dyn ScheduledPhaseController>,
    failures: Rc<GraphPhaseFailures>,
    events: RefCell<Option<mpsc::UnboundedReceiver<GraphExecutionEvent>>>,
    captured: Rc<RefCell<Vec<CapturedGraphRecord>>>,
    supplement: Rc<RefCell<GraphPhaseSupplement>>,
    terminal_callback: Option<GraphTraceTerminalCallback>,
    record_callback: Option<GraphRecordCallback>,
    progress: Rc<GraphPhaseProgress>,
    adaptive_sampler: Option<SharedWindowSampler>,
    control_gate: Option<Rc<crate::graph::credit_work::directive::GraphPhaseControl>>,
    warmup_directive: bool,
    /// This phase replays a recorded `fixed_schedule` timeline. Its sending
    /// deadline releases recorded join holds (oracle
    /// `expire_replay_deadlines`), so a parent recorded past the cutoff does
    /// not hold the phase open until its recorded instant.
    fixed_schedule: bool,
    credit_drain: Option<ControllerGraphLane>,
    sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>>,
    drain_stop: Rc<GraphRecordDrainStop>,
    drain_task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    workload_completion: Rc<GraphWorkloadCompletion>,
    setup_error: Option<String>,
    /// Warmup lane driver (`agentic_cache_warmup_duration` recycle or AgentX
    /// lane-prime). When present, [`execute`](PhaseExecution::execute) drives it
    /// in place of the single-pass workload and `stop_issuing` latches its cancel;
    /// `None` leaves the phase on the single-pass workload path.
    pressure_recycle: Option<Rc<GraphPressureRecycle>>,
    /// Consume-once WARMUP -> PROFILING handoff slot, shared with the factory and
    /// every phase. A warmup phase with a pressure recycle, or an ordinary
    /// warmup immediately followed by a full pass, STASHES a [`GraphWarmupHandoff`]
    /// here at the end of [`finalize`](PhaseExecution::finalize) (after its drain
    /// completes); non-warmup phases never write it.
    warmup_handoff: Rc<RefCell<Option<GraphWarmupHandoff>>>,
    /// Private classification of the phase's existing terminal obligation.
    drain_requirement: DrainRequirement,
    /// The AgentPerf v2 loop lane driver of a loop profiling phase.
    loop_replay: Option<LoopDriver>,
}

impl GraphWorkloadCompletion {
    fn begin(&self) -> bool {
        !self.started.replace(true)
    }

    fn finish(&self, result: Result<(), String>) {
        let mut stored = self.result.borrow_mut();
        if stored.is_none() {
            *stored = Some(result);
            self.notify.notify_waiters();
        }
    }

    fn install_task(&self, task: tokio::task::JoinHandle<()>) {
        *self.task.borrow_mut() = Some(task);
    }

    fn abort_for_force_completion(&self) {
        self.forced.set(true);
        if let Some(task) = self.task.borrow().as_ref() {
            task.abort();
        }
    }

    async fn wait_if_started(&self) -> Result<(), PhaseExecutionError> {
        if !self.started.get() {
            return Ok(());
        }
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result) = self.result.borrow().clone() {
                return result.map_err(PhaseExecutionError::new);
            }
            notified.await;
        }
    }

    async fn join_if_started(&self) -> Result<(), PhaseExecutionError> {
        if !self.started.get() {
            return Ok(());
        }
        let task = self.task.borrow_mut().take();
        let Some(task) = task else {
            return Err(PhaseExecutionError::new(
                "graph workload task was not retained",
            ));
        };
        match task.await {
            Ok(()) => Ok(()),
            Err(error) if error.is_cancelled() && self.forced.get() => Ok(()),
            Err(error) => Err(PhaseExecutionError::new(format!(
                "graph workload task failed: {error}"
            ))),
        }
    }
}

struct GraphWorkloadTaskGuard {
    completion: Rc<GraphWorkloadCompletion>,
}

impl Drop for GraphWorkloadTaskGuard {
    fn drop(&mut self) {
        if self.completion.result.borrow().is_some() {
            return;
        }
        let result = if self.completion.forced.get() {
            Ok(())
        } else if std::thread::panicking() {
            Err("graph workload task panicked".into())
        } else {
            Err("graph workload task was cancelled".into())
        };
        self.completion.finish(result);
    }
}

#[cfg(test)]
thread_local! {
    /// Test-injected record-drain consumer lag on the phase Clock. It models a
    /// drain whose cross-thread wake is scheduled after the workload's local
    /// completion chain, with every emitted event still queued on its lane.
    static DRAIN_CONSUMER_LAG_NS: Cell<i64> = const { Cell::new(0) };
}

impl GraphPhaseExecution {
    fn execute_graph_workload(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        // Extended warmup uses the Clock-bounded recycle loop instead of one pass.
        if let Some(recycle) = self.pressure_recycle.clone() {
            let failures = self.failures.clone();
            return Box::pin(async move {
                let run = recycle.run();
                let failed = failures.wait();
                tokio::pin!(run);
                tokio::pin!(failed);
                tokio::select! {
                    biased;
                    () = &mut failed => Err(PhaseExecutionError::new(
                        failures.first().unwrap_or_else(|| "graph warmup cache pressure failed".into())
                    )),
                    () = &mut run => match failures.first() {
                        Some(error) => Err(PhaseExecutionError::new(error)),
                        None => Ok(()),
                    },
                }
            });
        }
        let workload = self.workload.clone();
        let context = self.context.clone();
        let controller = self.controller.clone();
        let failures = self.failures.clone();
        let completion = self.workload_completion.clone();
        let fixed_schedule = self.fixed_schedule;
        let clock = self.clock.clone();
        let progress = self.progress.clone();
        let loop_replay = self.loop_replay.clone();
        if completion.begin() {
            let task_completion = completion.clone();
            let completion_guard = GraphWorkloadTaskGuard {
                completion: completion.clone(),
            };
            let task = tokio::task::spawn_local(async move {
                let _completion_guard = completion_guard;
                let execute = workload.execute();
                let adaptive_stop = controller.wait_until_stop();
                let failed = failures.wait();
                // A fixed-schedule replay marks sending complete as soon as its
                // roots are admitted, so the phase runner's sending timeout
                // never fires and `stop_issuing` never runs. Without this arm a
                // recorded join hold past the phase duration keeps the trace
                // (and the phase) alive until its recorded instant. Release it
                // at the authored sending deadline, matching the oracle's
                // `expire_replay_deadlines` at sending-complete.
                let sending_deadline_ns = fixed_schedule
                    .then(|| context.sending_deadline_ns())
                    .flatten();
                let sending_deadline = async move {
                    match sending_deadline_ns {
                        Some(deadline_ns) => clock.sleep_until(deadline_ns).await,
                        None => std::future::pending().await,
                    }
                };
                // Every loop lane passed its slice: stop issuing roots and
                // children and wait only for requests already on the wire.
                let loop_finished = async move {
                    match loop_replay {
                        Some(loop_replay) => loop_replay.wait_finished().await,
                        None => std::future::pending().await,
                    }
                };
                tokio::pin!(execute);
                tokio::pin!(adaptive_stop);
                tokio::pin!(failed);
                tokio::pin!(sending_deadline);
                tokio::pin!(loop_finished);
                let result = tokio::select! {
                    biased;
                    () = &mut failed => {
                        let error = PhaseExecutionError::new(
                            failures.first().unwrap_or_else(|| "graph phase failed".into())
                        );
                        workload.cancel();
                        Err(error)
                    }
                    () = &mut adaptive_stop => {
                        workload.cancel();
                        // Close admissions rather than freezing sends: an
                        // admitted trace keeps dispatching children after an
                        // adaptive stop, and a hard freeze would reject each of
                        // those sends with `SentAfterFreeze` and fail the phase.
                        context.close_graph_admissions();
                        execute.await
                            .map(|_| ())
                            .map_err(|error| PhaseExecutionError::new(error.to_string()))
                    }
                    () = &mut sending_deadline => {
                        // The sending cutoff is not a cancellation: latch
                        // truncation on the traces still in flight so a node
                        // parked on a recorded join hold wakes, refuses its
                        // gated dispatch, and ends its trace `Ok` with the
                        // downstream subtree truncated. The proactive latch
                        // bypasses the per-node stop checker, so record the
                        // same truncation mark the checker would have.
                        progress.note_sending_cutoff_truncations();
                        if let Err(error) = workload.truncate_inflight() {
                            failures.record(format!(
                                "graph cutoff truncation failed: {error}"
                            ));
                        }
                        execute.await
                            .map(|_| ())
                            .map_err(|error| PhaseExecutionError::new(error.to_string()))
                    }
                    () = &mut loop_finished => {
                        // Oracle `finish_loop`: no turn of any kind is sent
                        // after the last slice, and the drain has no grace
                        // period. Ending graph issuance through the phase lifts
                        // the duration+grace return deadline, as the trajectory
                        // route does, so a slice request still on the wire is
                        // measured rather than cancelled; it closes admissions
                        // (not a hard sent freeze), so a trace already
                        // dispatching settles its send. Truncation wakes every
                        // trace parked on a delay or a join and ends it `Ok`.
                        context.finish_graph_issuance();
                        workload.cancel();
                        progress.note_sending_cutoff_truncations();
                        if let Err(error) = workload.truncate_inflight() {
                            failures.record(format!(
                                "graph loop finish truncation failed: {error}"
                            ));
                        }
                        execute.await
                            .map(|_| ())
                            .map_err(|error| PhaseExecutionError::new(error.to_string()))
                    }
                    result = &mut execute => result
                        .map(|_| ())
                        .map_err(|error| PhaseExecutionError::new(error.to_string())),
                };
                task_completion.finish(result.map_err(|error| error.to_string()));
            });
            completion.install_task(task);
        }
        Box::pin(async move { completion.wait_if_started().await })
    }

    fn start_record_drain(&self) -> Result<()> {
        ensure!(
            self.drain_task.borrow().is_none(),
            "graph record drain was already started"
        );
        let mut events = self
            .events
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow!("graph record receiver was already consumed"))?;
        let captured = self.captured.clone();
        let supplement = self.supplement.clone();
        let terminal_callback = self.terminal_callback.clone();
        let record_callback = self.record_callback.clone();
        let phase_identity = self.phase_identity.clone();
        let sampler = self.adaptive_sampler.clone();
        let credit_drain = self.credit_drain.clone();
        let progress = self.progress.clone();
        let stop = self.drain_stop.clone();
        #[cfg(test)]
        let (lag_clock, consumer_lag_ns) =
            (self.clock.clone(), DRAIN_CONSUMER_LAG_NS.with(Cell::get));
        *self.drain_task.borrow_mut() = Some(tokio::task::spawn_local(async move {
            #[cfg(test)]
            if consumer_lag_ns > 0 {
                lag_clock.sleep(consumer_lag_ns).await;
            }
            let consume = |event: GraphExecutionEvent| {
                if let Some(lane) = &credit_drain {
                    lane.observe_execution(&event);
                }
                ingest_graph_execution_event_for_phase(
                    &captured,
                    &supplement,
                    sampler.as_ref(),
                    &progress,
                    &phase_identity,
                    terminal_callback.as_ref(),
                    record_callback.as_ref(),
                    event,
                );
            };
            loop {
                while let Ok(event) = events.try_recv() {
                    consume(event);
                }
                if stop.stopped.get() {
                    return;
                }
                let stopped = stop.notify.notified();
                tokio::pin!(stopped);
                stopped.as_mut().enable();
                if stop.stopped.get() {
                    continue;
                }
                tokio::select! {
                    biased;
                    event = events.recv() => match event {
                        Some(event) => consume(event),
                        None => return,
                    },
                    () = &mut stopped => {}
                }
            }
        }));
        Ok(())
    }
}

/// Wait until the record drain ingests every event emitted before this call.
async fn await_event_ingestion(
    placement: &ObservedRunnerGraphPlacement,
) -> Result<(), PhaseExecutionError> {
    let acknowledged = placement.ingestion_fence().map_err(|error| {
        PhaseExecutionError::new(format!("graph event ingestion fence failed: {error}"))
    })?;
    acknowledged.await.map_err(|_| {
        PhaseExecutionError::new("graph record drain ended before ingesting the workload's events")
    })
}

#[allow(clippy::too_many_arguments)]
fn ingest_graph_execution_event_for_phase(
    captured: &Rc<RefCell<Vec<CapturedGraphRecord>>>,
    supplement: &Rc<RefCell<GraphPhaseSupplement>>,
    sampler: Option<&SharedWindowSampler>,
    progress: &GraphPhaseProgress,
    identity: &PhaseIdentity,
    terminal_callback: Option<&GraphTraceTerminalCallback>,
    record_callback: Option<&GraphRecordCallback>,
    mut event: GraphExecutionEvent,
) {
    if let GraphExecutionEvent::Record { record, .. } = &mut event {
        identity.record_identity().stamp(&mut record.ingest);
    }
    ingest_graph_execution_event(
        captured,
        supplement,
        sampler,
        progress,
        GraphEventCallbacks {
            terminal: terminal_callback,
            record: record_callback,
        },
        Some(identity.phase_index),
        event,
    );
}

#[derive(Default)]
struct GraphEventCallbacks<'a> {
    terminal: Option<&'a GraphTraceTerminalCallback>,
    record: Option<&'a GraphRecordCallback>,
}

fn ingest_graph_execution_event(
    captured: &Rc<RefCell<Vec<CapturedGraphRecord>>>,
    supplement: &Rc<RefCell<GraphPhaseSupplement>>,
    sampler: Option<&SharedWindowSampler>,
    progress: &GraphPhaseProgress,
    callbacks: GraphEventCallbacks<'_>,
    execution_phase_index: Option<usize>,
    event: GraphExecutionEvent,
) {
    let GraphEventCallbacks {
        terminal: terminal_callback,
        record: record_callback,
    } = callbacks;
    match event {
        GraphExecutionEvent::NodeIssued { trace_id, .. } => {
            progress.issued(&trace_id);
        }
        GraphExecutionEvent::TraceSupplement { supplement: trace } => {
            // Completed traces fold as successful; trial-local failures
            // ship with completed=false as retained partial evidence (the
            // whole-system replay record's containment). Both must reach the
            // fold — dropping the incomplete trace would report a failed
            // trial with zero evidence instead of its measured prefix.
            if let Err(error) = supplement.borrow_mut().push(trace.clone()) {
                progress.failures.record(error.to_string());
                return;
            }
            if let Some(callback) = terminal_callback
                && let Err(error) = callback(&trace)
            {
                progress
                    .failures
                    .record(format!("persisting graph trace checkpoint: {error:#}"));
            }
        }
        GraphExecutionEvent::FirstToken { trace_id, uuid } => {
            progress.first_token(&trace_id, uuid);
        }
        GraphExecutionEvent::NodeFinished {
            trace_id,
            node_id,
            finished,
            ..
        } => {
            if !progress.finished(&trace_id, &finished) {
                return;
            }
            if let Some(sampler) = sampler {
                let sample = (finished.settlement.terminal
                    == aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed)
                    .then(|| {
                        finished.observations.as_ref().and_then(|observations| {
                            crate::adaptive::RequestSample::from_request_scalars(
                                finished.latency_started_ns,
                                finished.run_origin_ns,
                                observations,
                            )
                        })
                    })
                    .flatten();
                sampler.borrow_mut().on_sample(
                    finished.request_started_ns,
                    finished.settlement.terminal,
                    sample,
                );
            }
            if let Some(node_id) = node_id.as_deref()
                && !finished.is_cancelled()
            {
                progress.observe_lane_return(&trace_id, node_id);
                if let Some(loop_replay) = &progress.loop_replay {
                    loop_replay.observe_return(&trace_id, node_id);
                }
            }
        }
        GraphExecutionEvent::Record {
            trace_id, record, ..
        } => {
            if !progress.record(&trace_id, &record) {
                return;
            }
            if let Some(callback) = record_callback {
                callback(&record, execution_phase_index);
            }
            captured.borrow_mut().push(CapturedGraphRecord {
                trace_id,
                record: *record,
            });
        }
        GraphExecutionEvent::TraceFinished {
            trace_id,
            node_count,
            requires_node_records,
            result,
        } => {
            if let Some(loop_replay) = &progress.loop_replay {
                loop_replay.trace_finished(&trace_id);
            }
            progress.complete(&trace_id, node_count, requires_node_records, &result);
        }
        GraphExecutionEvent::TraceComplete {
            trace_id,
            node_count,
            requires_node_records,
            ..
        } => {
            progress.complete_reports(&trace_id, node_count, requires_node_records);
        }
        GraphExecutionEvent::ReportFailure { trace_id, error } => {
            progress.failures.record(format!(
                "graph trace {trace_id:?} reporting failed: {error}"
            ));
        }
        GraphExecutionEvent::IngestionFence { ingested } => {
            // The waiter may already have been cancelled with its phase.
            let _ = ingested.send(());
        }
        GraphExecutionEvent::BranchTally {
            children_spawned,
            children_completed,
            children_errored,
            children_truncated,
            children_delayed,
            joins_suppressed,
            parents_suspended,
            parents_resumed,
            graphs_admitted,
            graphs_completed_to_end,
            ..
        } => {
            let mut tally = progress.branch_tally.borrow_mut();
            let stats = tally.get_or_insert_with(BranchStats::default);
            stats.children_spawned += children_spawned;
            stats.children_completed += children_completed;
            stats.children_errored += children_errored;
            stats.children_truncated += children_truncated;
            stats.children_delayed += children_delayed;
            stats.joins_suppressed += joins_suppressed;
            stats.parents_suspended += parents_suspended;
            stats.parents_resumed += parents_resumed;
            stats.graphs_admitted += graphs_admitted;
            stats.graphs_completed_to_end += graphs_completed_to_end;
        }
    }
}

impl PhaseExecution for GraphPhaseExecution {
    fn configure(&self, config: &PhaseConfig) -> Result<(), PhaseExecutionError> {
        if let Some(error) = &self.setup_error {
            return Err(PhaseExecutionError::new(error.clone()));
        }
        if self.adaptive_control_variable != Some(AdaptiveControlVariable::Concurrency)
            && let (Some(limit), Some(slots)) = (config.concurrency, &self.session_slots)
        {
            slots.set_limit(limit);
        }
        if self.adaptive_control_variable != Some(AdaptiveControlVariable::PrefillConcurrency)
            && let Some(limit) = self.prefill_initial
        {
            self.placement
                .set_prefill_limit(limit)
                .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
        }
        Ok(())
    }

    fn setup(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let sidecars = self.sidecars.clone();
        let clock = self.clock.clone();
        let control = self.control_gate.clone();
        Box::pin(async move {
            start_phase_sidecars(&sidecars, clock.as_ref(), "graph").await?;
            if let Some(control) = control {
                control.start().await?;
            }
            Ok(())
        })
    }

    fn start_ramps(&self) -> Result<(), PhaseExecutionError> {
        self.start_record_drain()
            .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
        self.controller
            .start()
            .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
        if let Some(error) = self.failures.first() {
            return Err(PhaseExecutionError::new(error));
        }
        Ok(())
    }

    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let workload = self.execute_graph_workload();
        // The runner freezes sent counts as soon as this future resolves, but
        // workload events reach accounting only through the record drain. A
        // worker-thread wake can schedule that drain after the workload's
        // local completion chain, so resolve only once the drain ingests a
        // fence queued behind every event the workload emitted.
        let fence = self
            .drain_task
            .borrow()
            .is_some()
            .then(|| self.placement.clone());
        let work: LocalPhaseFuture<Result<(), PhaseExecutionError>> = Box::pin(async move {
            workload.await?;
            match fence {
                Some(placement) => await_event_ingestion(&placement).await,
                None => Ok(()),
            }
        });
        match self.control_gate.clone().filter(|_| self.warmup_directive) {
            Some(control) => Box::pin(async move { control.execute_warmup(work).await }),
            None => work,
        }
    }

    fn stop_issuing(&self) {
        if let Some(recycle) = &self.pressure_recycle {
            recycle.cancel();
        }
        self.workload.cancel();
        // The sending cutoff is not a cancellation: latch truncation on the
        // traces still in flight so a node parked on an edge/firing delay
        // wakes, refuses its gated dispatch, and ends its trace `Ok` with the
        // downstream subtree truncated. Without this the trace holds the
        // phase open until the grace period aborts it (on the graph
        // arm). A placement that cannot reach its live traces reports the
        // failure here rather than silently idling; the phase still drains.
        //
        // The latch bypasses the per-node stop checker that would otherwise
        // record the truncation, so the same mark has to be recorded here, as
        // the fixed-schedule cutoff arm already does. Without it a trace the
        // cutoff cut mid-chain ends `Ok` but short of its expected node count,
        // and `complete` reports the shortfall as errored returns and as a
        // fatal accounting failure.
        //
        // `stop_issuing` also runs on the failure and cancel paths, so the mark
        // is recorded there too. That is inert: `complete` consults the ledger
        // only for a trace that ends `Ok`, and `note` is idempotent.
        self.progress.note_sending_cutoff_truncations();
        if let Err(error) = self.workload.truncate_inflight() {
            self.failures
                .record(format!("graph cutoff truncation failed: {error}"));
        }
    }

    fn cancel_inflight(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let result = self
            .placement
            .cancel_inflight()
            .map_err(|error| PhaseExecutionError::new(error.to_string()));
        Box::pin(async move { result })
    }

    fn release_stuck_slots(&self) -> ReleasedStuckSlots {
        self.placement.force_complete();
        self.workload.force_abort_trace_tasks();
        self.workload_completion.abort_for_force_completion();
        if let Some(recycle) = &self.pressure_recycle {
            recycle.abort_lanes();
        }
        ReleasedStuckSlots::default()
    }

    fn stop_ramps(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let controller = self.controller.clone();
        let failures = self.failures.clone();
        let completion = self.workload_completion.clone();
        Box::pin(async move {
            let result = async {
                controller
                    .stop()
                    .await
                    .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                match failures.first() {
                    Some(error) => Err(PhaseExecutionError::new(error)),
                    None => Ok(()),
                }
            }
            .await;
            if result.is_err() {
                completion.execution_failed.set(true);
            }
            result
        })
    }

    fn finalize(&self, phase_succeeded: bool) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        if let Some((unfinished, total)) = self
            .loop_replay
            .as_ref()
            .and_then(LoopDriver::unfinished_slices)
            && unfinished > 0
        {
            tracing::warn!(
                unfinished,
                total,
                "Loop: stopped with {unfinished} of {total} slices unfinished, so these \
                 results do not cover the whole loop."
            );
        }
        let drain = self.drain_task.borrow_mut().take();
        let drain_stop = self.drain_stop.clone();
        let workload_completion = self.workload_completion.clone();
        let workload = self.workload.clone();
        let placement = self.placement.clone();
        let failures = self.failures.clone();
        let sidecars = self.sidecars.clone();
        let clock = self.clock.clone();
        let progress = self.progress.clone();
        let pressure_recycle = self.pressure_recycle.clone();
        let warmup_handoff = self.warmup_handoff.clone();
        let drain_requirement = self.drain_requirement;
        let requires_frontier = self.warmup_directive && pressure_recycle.is_some();
        let control = self.control_gate.clone().filter(|_| self.warmup_directive);
        let credit_drain = self.credit_drain.clone();
        let finalized = async move {
            let workload_result = workload_completion.wait_if_started().await;
            if workload_result.is_err() {
                // A primary workload failure has no grace-return path: the phase runner
                // enters failure finalization immediately. Retain handles until this
                // boundary, then abort non-cooperative trace work before joining it.
                placement.force_complete();
                workload.force_abort_trace_tasks();
            }
            if (workload_result.is_err() || failures.first().is_some())
                && let Some(recycle) = &pressure_recycle
            {
                // Ordinary cancellation drains cooperatively so each admitted
                // lane can emit its terminal; a primary failure aborts instead.
                recycle.abort_lanes();
            }
            let workload_join_result = workload_completion.join_if_started().await;
            let trace_join_result = workload
                .join_trace_tasks()
                .await
                .map_err(|error| PhaseExecutionError::new(error.to_string()));
            let pressure_join_result = match &pressure_recycle {
                Some(recycle) => recycle.stop_and_join_lanes().await,
                None => Ok(()),
            };
            drain_stop.stop();
            let drain_result = if let Some(drain) = drain {
                drain.await.map_err(|error| {
                    PhaseExecutionError::new(format!("graph record drain failed: {error}"))
                })
            } else {
                Ok(())
            };
            // A failed workload can lose its command/report pump before a
            // trace's original terminal is delivered. The joined native event
            // owners still settle the credit; submit it on every exit.
            let credit_result = match credit_drain {
                Some(lane) => lane.finish_execution_returns().await.map_err(|error| {
                    PhaseExecutionError::new(format!("graph execution returns failed: {error:#}"))
                }),
                None => Ok(()),
            };
            workload_completion.drained.set(
                workload_join_result.is_ok()
                        && trace_join_result.is_ok()
                        // Only consumed TraceComplete events remove admitted traces.
                        // Their placement await follows the worker's terminal result;
                        // a cancelled proxy or cancellation ack cannot empty this map.
                        && progress.traces.borrow().is_empty(),
            );
            let phase_succeeded = phase_succeeded
                && [
                    &workload_result,
                    &workload_join_result,
                    &trace_join_result,
                    &pressure_join_result,
                    &drain_result,
                    &credit_result,
                ]
                .into_iter()
                .all(|result| result.is_ok())
                && failures.first().is_none()
                && (!progress.is_warmup || progress.warmup_failed_trace_ids.borrow().is_empty())
                && (!requires_frontier || progress.traces.borrow().is_empty());
            let sidecar_result =
                finish_phase_sidecars(&sidecars, clock.as_ref(), "graph", phase_succeeded).await;
            let mut errors = Vec::new();
            for result in [
                workload_result,
                workload_join_result,
                trace_join_result,
                pressure_join_result,
                drain_result,
                credit_result,
                sidecar_result,
            ] {
                if let Err(error) = result {
                    errors.push(error.to_string());
                }
            }
            if let Some(error) = failures.first() {
                errors.push(error);
            }
            // Drain completes the warmup failure ledger before profiling begins.
            if progress.is_warmup && !progress.warmup_failed_trace_ids.borrow().is_empty() {
                errors.push(
                    "warmup phase recorded terminal trace failures; aborting before profiling"
                        .to_owned(),
                );
            }
            if requires_frontier && !progress.traces.borrow().is_empty() {
                errors.push("warmup directive did not drain its frontier records".to_owned());
            }
            if !errors.is_empty() {
                return Err(PhaseExecutionError::new(errors.join("; ")));
            }
            // Stash a handoff only after every lane return completes without
            // failure; an incomplete ledger could refire server-executed nodes.
            // Both extended cache-pressure and AgentX lane-prime install a recycle.
            // An ordinary warmup followed by sessions=all instead needs only its
            // admitted-root cursor: its completed roots have no live lane frontier.
            if progress.is_warmup
                && progress.traces.borrow().is_empty()
                && failures.first().is_none()
            {
                let payload = match drain_requirement {
                    DrainRequirement::Payload(RequiredGraphHandoff::LaneFrontier)
                    | DrainRequirement::PayloadAndBarrier(RequiredGraphHandoff::LaneFrontier) => {
                        let recycle = pressure_recycle.as_ref().ok_or_else(|| {
                            PhaseExecutionError::new(
                                "graph frontier handoff has no warmup lane driver",
                            )
                        })?;
                        Some(build_warmup_handoff(
                            &progress.lanes,
                            recycle.pressure_lane_count.get(),
                        ))
                    }
                    DrainRequirement::Payload(RequiredGraphHandoff::CorpusCursor)
                    | DrainRequirement::PayloadAndBarrier(RequiredGraphHandoff::CorpusCursor) => {
                        let mut handoff = build_warmup_handoff(&progress.lanes, 0);
                        handoff.corpus_cursor = progress.outcome.borrow().admitted;
                        Some(handoff)
                    }
                    DrainRequirement::None | DrainRequirement::Barrier => None,
                };
                if let Some(payload) = payload {
                    let mut slot = warmup_handoff.borrow_mut();
                    if slot.is_some() {
                        return Err(PhaseExecutionError::new(
                            "graph warmup cannot replace an unconsumed handoff",
                        ));
                    }
                    *slot = Some(payload);
                }
            }
            Ok(())
        };
        let completion = self.workload_completion.clone();
        Box::pin(async move {
            let result = async {
                let result = finalized.await;
                if let Some(control) = control {
                    control.finish_warmup(result.is_ok()).await?;
                }
                result
            }
            .await;
            if result.is_err() {
                completion.execution_failed.set(true);
            }
            result
        })
    }
}

impl PhaseExecutionFactory for GraphPhaseExecutionFactory {
    fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        let Some(mut prepared) = self.phases.borrow_mut().remove(&config.phase_index) else {
            return Rc::new(FailedGraphPhaseExecution {
                error: format!("graph phase {:?} has no prepared execution plan", config.id),
            });
        };
        let drain_requirement =
            graph_drain_requirement(&prepared, &self.ordinary_full_pass_warmups);
        let pressure_prepared = prepared.pressure.take();
        let lanes = Rc::new(GraphLaneLedger::default());
        if prepared.is_warmup {
            *self.warmup_lane_ledger.borrow_mut() = Some(lanes.clone());
        }
        let progress = Rc::new(
            GraphPhaseProgress::new(
                Rc::new(context.clone()),
                prepared.failures.clone(),
                self.outcome.clone(),
                self.measured.clone(),
                lanes,
                prepared.is_warmup,
                self.warmup_failed_trace_ids.clone(),
                prepared.dag_child_truncations.clone(),
                self.branch_tally.clone(),
            )
            .with_loop_replay(prepared.loop_replay.clone()),
        );
        let observer = Rc::new(GraphPhaseWorkloadObserver {
            progress: progress.clone(),
            failures: prepared.failures.clone(),
        });
        let mut setup_error = None;
        let base_workload = if let Some(kind) = prepared.required_handoff {
            let Some(resume) = prepared.resume.take() else {
                return Rc::new(FailedGraphPhaseExecution {
                    error: format!(
                        "graph phase {:?} requires a {kind:?} warmup handoff but has no prepared resume inputs",
                        config.id
                    ),
                });
            };
            // Only this prepared receiver may consume the payload. Absence is
            // a failed create, never permission to execute a fresh workload.
            let Some(handoff) = self.warmup_handoff.borrow_mut().take() else {
                return Rc::new(FailedGraphPhaseExecution {
                    error: format!(
                        "graph phase {:?} requires a finalized {kind:?} warmup handoff, but it is absent or already consumed",
                        config.id
                    ),
                });
            };
            match rebuild_resume_workload(&resume, prepared.placement.clone(), &handoff) {
                Ok(workload) => workload,
                Err(error) => {
                    return Rc::new(FailedGraphPhaseExecution {
                        error: format!(
                            "building required {kind:?} warmup handoff resume workload: {error:#}"
                        ),
                    });
                }
            }
        } else {
            prepared.workload
        };
        let workload = Rc::new(base_workload.with_observer(observer));
        let mut controller = prepared.controller;
        let adaptive_control_variable = prepared
            .adaptive
            .as_ref()
            .map(|adaptive| adaptive.control_variable);
        let adaptive_sampler = prepared.controller_sampler.or_else(|| {
            prepared.adaptive.map(|adaptive| {
                let sampler: SharedWindowSampler = Rc::new(RefCell::new(Box::new(
                    TumblingWindowSampler::new(context.clock().now_ns()),
                )));
                match graph_adaptive_actuator(
                    &adaptive,
                    prepared.session_slots.clone(),
                    prepared.intervals.clone(),
                    prepared.placement.clone(),
                )
                .and_then(|actuator| {
                    build_adaptive_scale(adaptive, context.clock(), actuator, sampler.clone())
                }) {
                    Ok(scale) => {
                        controller = Rc::new(AdaptiveScheduledPhaseController::new(
                            scale,
                            controller.clone(),
                        ));
                    }
                    Err(error) => setup_error = Some(error.to_string()),
                }
                sampler
            })
        });
        let sidecars = self
            .sidecars
            .borrow_mut()
            .remove(&config.phase_index)
            .unwrap_or_default();
        // Bind extended warmup recycle to this phase's placement and progress.
        let pressure_recycle = pressure_prepared.map(|prepared_pressure| {
            Rc::new(GraphPressureRecycle {
                prepared: prepared_pressure,
                clock: context.clock(),
                placement: prepared.placement.clone(),
                progress: progress.clone(),
                cancelled: Rc::new(Cell::new(false)),
                cancel_notify: Rc::new(Notify::new()),
                pressure_lane_count: Cell::new(0),
                lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
                trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
            })
        });
        let completion = Rc::new(GraphWorkloadCompletion::default());
        self.completions
            .borrow_mut()
            .insert(prepared.phase_identity.phase_index, completion.clone());
        Rc::new(GraphPhaseExecution {
            phase_identity: prepared.phase_identity,
            clock: context.clock(),
            context,
            workload,
            placement: prepared.placement,
            session_slots: prepared.session_slots,
            prefill_initial: prepared.prefill_initial,
            adaptive_control_variable,
            controller,
            failures: prepared.failures,
            events: RefCell::new(Some(prepared.events)),
            captured: self.captured.clone(),
            supplement: self.supplement.clone(),
            terminal_callback: self.terminal_callback.clone(),
            record_callback: self.record_callback.clone(),
            progress,
            adaptive_sampler,
            control_gate: prepared.control_gate,
            warmup_directive: prepared.warmup_directive,
            fixed_schedule: prepared.fixed_schedule,
            credit_drain: prepared.credit_drain,
            sidecars,
            drain_stop: Rc::new(GraphRecordDrainStop::default()),
            drain_task: RefCell::new(None),
            workload_completion: completion,
            setup_error,
            pressure_recycle,
            warmup_handoff: self.warmup_handoff.clone(),
            drain_requirement,
            loop_replay: prepared.loop_replay,
        })
    }

    fn cancel_all(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let errors = self
            .placements
            .iter()
            .enumerate()
            .filter_map(|(index, placement)| {
                placement
                    .cancel_inflight()
                    .err()
                    .map(|error| format!("placement {index}: {error}"))
            })
            .collect::<Vec<_>>();
        let result = if errors.is_empty() {
            Ok(())
        } else {
            Err(PhaseExecutionError::new(format!(
                "cancelling graph placements: {}",
                errors.join("; ")
            )))
        };
        Box::pin(async move { result })
    }
}

struct FailedGraphPhaseExecution {
    error: String,
}

impl PhaseExecution for FailedGraphPhaseExecution {
    fn configure(&self, _config: &PhaseConfig) -> Result<(), PhaseExecutionError> {
        Err(PhaseExecutionError::new(self.error.clone()))
    }

    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let error = PhaseExecutionError::new(self.error.clone());
        Box::pin(async move { Err(error) })
    }
}

fn graph_adaptive_actuator(
    config: &AdaptiveRunConfig,
    session_slots: Option<Rc<SlotPool>>,
    intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    placement: Rc<dyn TracePlacement>,
) -> Result<Rc<dyn ControlActuator>> {
    Ok(match config.control_variable {
        AdaptiveControlVariable::Concurrency => Rc::new(SessionConcurrencyActuator::new(
            session_slots
                .ok_or_else(|| anyhow!("adaptive graph concurrency requires session admission"))?,
            integer_adaptive_bound(config.minimum, "concurrency minimum")?,
            integer_adaptive_bound(config.maximum, "concurrency maximum")?,
        )?),
        AdaptiveControlVariable::PrefillConcurrency => Rc::new(GraphPrefillActuator::new(
            placement,
            integer_adaptive_bound(config.minimum, "prefill minimum")?,
            integer_adaptive_bound(config.maximum, "prefill maximum")?,
        )?),
        AdaptiveControlVariable::RequestRate => Rc::new(RequestRateActuator::new(
            intervals,
            config.minimum,
            config.maximum,
        )?),
        AdaptiveControlVariable::Users => {
            bail!("adaptive users is not defined for graph phases")
        }
    })
}

struct GraphPrefillActuator {
    placement: Rc<dyn TracePlacement>,
    minimum: usize,
    maximum: usize,
    current: Cell<usize>,
}

impl GraphPrefillActuator {
    fn new(placement: Rc<dyn TracePlacement>, minimum: usize, maximum: usize) -> Result<Self> {
        ensure!(
            minimum > 0,
            "adaptive graph prefill minimum must be positive"
        );
        ensure!(
            maximum > minimum,
            "adaptive graph prefill maximum must be greater than minimum"
        );
        Ok(Self {
            placement,
            minimum,
            maximum,
            current: Cell::new(minimum),
        })
    }
}

impl ControlActuator for GraphPrefillActuator {
    fn variable(&self) -> &'static str {
        "prefill_concurrency"
    }

    fn minimum(&self) -> f64 {
        self.minimum as f64
    }

    fn maximum(&self) -> f64 {
        self.maximum as f64
    }

    fn current(&self) -> f64 {
        self.current.get() as f64
    }

    fn set(&self, value: f64) -> Result<f64, AdaptiveError> {
        if !value.is_finite() {
            return Err(AdaptiveError::Actuator(format!(
                "graph prefill control value must be finite, got {value}"
            )));
        }
        let value = value
            .clamp(self.minimum as f64, self.maximum as f64)
            .trunc() as usize;
        self.placement
            .set_prefill_limit(value)
            .map_err(|error| AdaptiveError::Actuator(error.to_string()))?;
        self.current.set(value);
        Ok(value as f64)
    }

    fn snapshot(&self) -> ControlSnapshot {
        ControlSnapshot {
            target_value: self.current(),
            actual_value: self.current(),
            active_users: None,
            retiring_users: None,
            cancelled: None,
        }
    }
}

/// Clock budget shared by all workers of one placement census.
const MEMORY_CENSUS_WORKER_BUDGET_NS: i64 = 2_000_000_000;

/// One root-scope retained census of the admitted graph input.
fn graph_phase_root_memory(input: &GraphInputBundle) -> MemoryFootprint {
    let mut tracker = MemoryTracker::default();
    tracker.inline_value("graph.runtime.root.bundle_owner", input);
    input.record_memory(&mut tracker);
    tracker.finish()
}

/// Run one retained-memory census and hand it to the sink.
///
/// Coordinator-driven and bounded: the root census walks the admitted bundle
/// (plans, arenas, and the shared store) exactly once on this reactor, and
/// each placement fans a worker-scope census out to its worker threads under
/// a shared clock deadline. Workers that cannot answer in budget are named in
/// the coverage's unavailable list — the census never fails the run, never
/// merges deduplication state across reactors, and never sums scopes.
async fn publish_graph_memory_inventory(
    sink: &Rc<dyn MemoryInventorySink>,
    point: MemoryInventoryPointV2,
    input: &GraphInputBundle,
    placements: &[Rc<dyn TracePlacement>],
    clock: &Rc<dyn Clock>,
) -> MemoryFootprint {
    let root = graph_phase_root_memory(input);
    let workers = census_graph_workers(placements, clock).await;
    // Admission and final censuses are both taken at worker-idle points:
    // live per-trace sinks are absent by construction (not zero), and
    // per-worker pins are labelled root-owned inside worker scopes rather
    // than byte-accounted. The on-demand active census is the follow-up
    // seam that may claim these classes.
    let coverage = memory_inventory_coverage(
        &workers,
        vec![
            MemoryInventoryClassV2::PlansArenas,
            MemoryInventoryClassV2::SharedStore,
        ],
        vec![
            MemoryInventoryClassV2::ActiveSinks,
            MemoryInventoryClassV2::Pins,
        ],
    );
    sink.publish(
        point,
        MemoryInventoryCensus {
            root: root.clone(),
            workers,
            coverage,
        },
    );
    root
}

/// Census every placement's workers, in phase-then-worker order; a worker
/// that cannot answer within the shared clock budget carries its own bounded
/// reason rather than failing the run.
async fn census_graph_workers(
    placements: &[Rc<dyn TracePlacement>],
    clock: &Rc<dyn Clock>,
) -> Vec<MemoryWorkerCensusEntry> {
    let mut workers = Vec::new();
    for (phase_index, placement) in placements.iter().enumerate() {
        for mut entry in placement
            .memory_census(clock.clone(), MEMORY_CENSUS_WORKER_BUDGET_NS)
            .await
        {
            if placements.len() > 1 {
                // Worker identities are placement-local; prefix the phase so
                // scopes stay unique when a run prepares several placements.
                entry.worker_id = format!("p{phase_index}.{}", entry.worker_id);
            }
            workers.push(MemoryWorkerCensusEntry {
                worker_id: entry.worker_id,
                result: entry.result,
            });
        }
    }
    workers
}

/// Publish one on-demand census: fresh worker-scope walks over the reused
/// admission root, labelled with the classes an active census covers.
async fn publish_graph_on_demand_census(
    sink: &Rc<dyn MemoryInventorySink>,
    placements: &[Rc<dyn TracePlacement>],
    admission_root: MemoryFootprint,
    clock: &Rc<dyn Clock>,
) {
    let workers = census_graph_workers(placements, clock).await;
    // On-demand censuses run mid-phase: live per-trace sinks are walked (a
    // busy structure becomes a `*_busy` unknown, never a raced read), while
    // per-worker pins stay labelled rather than byte-accounted until the
    // store-side scoped pin visitor exists. `ActiveSinks` is claimed only
    // when a worker's walk actually saw an active trace — an early trigger
    // with no live sinks lists it absent, not present-but-empty.
    let any_active_sink = workers.iter().any(|entry| {
        entry.result.as_ref().ok().is_some_and(|footprint| {
            footprint
                .components
                .iter()
                .any(|row| row.name == "graph.runtime.worker.active" && row.elements > 0)
        })
    });
    let coverage = memory_inventory_coverage(
        &workers,
        if any_active_sink {
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
                MemoryInventoryClassV2::ActiveSinks,
            ]
        } else {
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
            ]
        },
        if any_active_sink {
            vec![MemoryInventoryClassV2::Pins]
        } else {
            vec![
                MemoryInventoryClassV2::ActiveSinks,
                MemoryInventoryClassV2::Pins,
            ]
        },
    );
    sink.publish(
        MemoryInventoryPointV2::OnDemand,
        MemoryInventoryCensus {
            root: admission_root,
            workers,
            coverage,
        },
    );
}

/// Phase observer decorator that runs one on-demand census per request on
/// the coordinator reactor at phase observation points — never on the
/// dispatch hot path. Requests do not queue: a second one while a census is
/// pending reports `already_applied` at the control boundary.
struct OnDemandCensusObserver {
    delegate: Rc<dyn PhaseObserver>,
    trigger: Arc<MemoryCensusTrigger>,
    sink: Rc<dyn MemoryInventorySink>,
    placements: Rc<Vec<Rc<dyn TracePlacement>>>,
    clock: Rc<dyn Clock>,
    /// The admission census's root footprint. The bundle and shared store
    /// are sealed before admission and never mutate during the run, so the
    /// root census is invariant and reused rather than re-walked at trigger
    /// time.
    admission_root: MemoryFootprint,
    /// The currently-running on-demand census's task, when one exists. A
    /// request arriving while a census runs stays pending and fires at the
    /// next observation after it completes; the final publication drains the
    /// handle first so the two never race.
    in_flight: Rc<RefCell<Option<tokio::task::JoinHandle<()>>>>,
}

impl OnDemandCensusObserver {
    fn maybe_census(&self) {
        {
            let mut in_flight = self.in_flight.borrow_mut();
            if let Some(handle) = in_flight.as_ref() {
                if handle.is_finished() {
                    in_flight.take();
                } else {
                    // One census at a time: a pending request fires at the
                    // next observation point after it completes.
                    return;
                }
            }
        }
        if !self.trigger.take() {
            return;
        }
        let sink = self.sink.clone();
        let placements = self.placements.clone();
        let clock = self.clock.clone();
        let root = self.admission_root.clone();
        // The observer runs on the coordinator's LocalSet; the census awaits
        // worker answers there and publishes when they complete.
        *self.in_flight.borrow_mut() = Some(tokio::task::spawn_local(async move {
            publish_graph_on_demand_census(&sink, &placements, root, &clock).await;
        }));
    }
}

impl PhaseObserver for OnDemandCensusObserver {
    fn on_phase_start(&self, config: &PhaseConfig, stats: PhaseStats) {
        self.delegate.on_phase_start(config, stats);
        self.maybe_census();
    }

    fn on_progress(&self, stats: PhaseStats) {
        self.delegate.on_progress(stats);
        self.maybe_census();
    }

    fn on_sending_complete(&self, stats: PhaseStats) {
        self.delegate.on_sending_complete(stats);
        self.maybe_census();
    }

    fn on_phase_complete(&self, stats: PhaseStats, branch_stats: Option<PhaseBranchStats>) {
        self.delegate.on_phase_complete(stats, branch_stats);
        self.maybe_census();
    }

    fn on_phases_complete(&self, stats: Vec<PhaseStats>) {
        self.delegate.on_phases_complete(stats);
    }

    fn wants_live_counters(&self) -> bool {
        self.delegate.wants_live_counters()
    }

    fn on_live_counters(&self, phase_index: usize, counters: Arc<PhaseLiveCounters>) {
        self.delegate.on_live_counters(phase_index, counters);
    }
}

/// Identify ordinary local warmups whose immediately following profiling phase
/// needs a sampler-consuming full-pass cursor handoff.
fn ordinary_full_pass_warmup_indices(
    phases: &[PhaseSpec],
    controller_owned: bool,
) -> HashSet<usize> {
    if controller_owned {
        return HashSet::new();
    }
    phases
        .windows(2)
        .enumerate()
        .filter_map(|(warmup_index, phases)| {
            let [warmup, profiling] = phases else {
                return None;
            };
            (warmup.common().is_warmup()
                && !matches!(warmup, PhaseSpec::FixedSchedule { .. })
                && !is_graph_warmup_directive(warmup.common())
                && profiling
                    .common()
                    .sessions
                    .is_some_and(PhaseSessions::is_all))
            .then_some(warmup_index)
        })
        .collect()
}

/// Lower and execute every authored graph phase through one lifecycle path.
#[allow(clippy::too_many_arguments)]
pub async fn run_graph_phases(
    phases: &[PhaseSpec],
    benchmark_id: &str,
    artifact_dir: &Path,
    input: &GraphInputBundle,
    clock: Rc<dyn Clock>,
    run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    rng_root: RngRoot,
    allow_dataset_wrap: bool,
    cache_bust_enabled: bool,
    t_star: TStarWindow,
    phase_sidecars: Vec<Vec<Rc<dyn ScheduledPhaseSidecar>>>,
    backends: &dyn GraphPhaseBackendFactory,
    on_failure: OnFailure,
    terminal_callback: Option<GraphTraceTerminalCallback>,
    record_callback: Option<GraphRecordCallback>,
    phase_observer: Rc<dyn PhaseObserver>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    controller_lane: Option<ControllerGraphLane>,
    memory: Option<MemoryInventoryPublication>,
) -> Result<GraphPhaseRunOutput> {
    let census_in_flight: Rc<RefCell<Option<tokio::task::JoinHandle<()>>>> =
        Rc::new(RefCell::new(None));
    let execution = async {
        // A phase whose trees are planned on demand has no recorded corpus to
        // over-subscribe, so the wrap gate does not apply to it.
        let planned_on_demand = backends.lazy_trace_source().is_some();
        validate_dataset_wrap_policy(
            phases,
            input,
            allow_dataset_wrap || cache_bust_enabled,
            planned_on_demand,
        )?;
        log_dataset_wrap_observability(
            phases,
            input,
            allow_dataset_wrap,
            cache_bust_enabled,
            planned_on_demand,
        );
        ensure!(
            phase_sidecars.len() == phases.len(),
            "graph phase sidecars must be provided one list per phase"
        );
        let partition = backends.partition_authority().resolve();
        if backends.loop_plan().is_some() {
            // Each loop lane owns a fixed place on the loop and its own root
            // sequence. Lowering prepends the primer-only WARMUP barrier to the
            // one authored PROFILING phase; another phase would replay the loop
            // again or split lanes it cannot see.
            ensure!(
                phases.len() == 2
                    && phases[0].common().is_warmup()
                    && !phases[1].common().is_warmup(),
                "the agentperf-v2 loop runs a synthetic warmup phase followed by one profiling phase"
            );
            ensure!(
                controller_lane.is_some() || partition.is_none(),
                "the agentperf-v2 loop does not support independent distributed worker groups; \
                 use centralized dispatch or a single-process run"
            );
        }
        let pressure_identity_mint = Rc::new(RefCell::new(
            aiperf_core::dispatch::identity::IdentityMint::default(),
        ));
        let session_slots = phases
            .iter()
            .any(graph_phase_uses_session_admission)
            .then(|| Rc::new(SlotPool::new(1)));
        // Phase configs are resolved before backend preparation because a worker
        // backend is built (and its OS threads spawned) inside `prepare_graph_phase`,
        // before any phase runner exists: the per-phase stop checker and run-state
        // mirror it gates DAG children on must already be in hand here, and the
        // runner factory below is handed the very same mirrors to republish into.
        let phase_configs = phases
            .iter()
            .enumerate()
            .map(|(index, spec)| phase_config(spec, phase_seamless_to_next(phases, index)))
            .collect::<Result<Vec<_>>>()?;
        let mut phase_configs = phase_configs;
        let authored_phase_indices = backends.authored_phase_indices();
        ensure!(
            authored_phase_indices.is_empty() || authored_phase_indices.len() == phases.len(),
            "the graph phase origin map has {} entries for {} executed phases",
            authored_phase_indices.len(),
            phases.len()
        );
        let authored_origin = |phase_index: usize| {
            if authored_phase_indices.is_empty() {
                Some(phase_index)
            } else {
                authored_phase_indices[phase_index]
            }
        };
        for (phase_index, config) in phase_configs.iter_mut().enumerate() {
            config.phase_index = phase_index;
            config.authored_phase_index = authored_origin(phase_index);
        }
        bound_unbound_warmup_phases(phases, &mut phase_configs)?;
        if controller_lane.is_some() {
            for (config, phase) in phase_configs.iter_mut().zip(phases) {
                if !is_graph_warmup_directive(phase.common()) {
                    // Only the controller ends a credit phase. A local duration/count
                    // gate could otherwise stop reading credits before their boundary.
                    config.stop = crate::timing::StopConfig::default();
                }
            }
        }
        let phase_configs = phase_configs;
        let dag_child_stops = phase_configs
            .iter()
            .zip(phases)
            .map(|(config, phase)| DagChildStopConfig {
                checker: Arc::new(StopChecker::new(&config.stop)),
                run_state: RunState::default().into_shared(),
                truncations: DagChildTruncationLedger::default(),
                request_budget: config
                    .stop
                    .total_expected_requests
                    .or_else(|| phase.common().warmup_requests_per_lane.map(|_| u64::MAX))
                    .map(GraphRequestBudget::new),
            })
            .collect::<Vec<_>>();
        let run_state_mirrors = phase_configs
            .iter()
            .zip(&dag_child_stops)
            .map(|(config, stop)| (config.id.clone(), stop.run_state.clone()))
            .collect::<HashMap<_, _>>();
        let mut prepared = Vec::with_capacity(phases.len());
        let mut profiling_index = 0usize;
        let mut local_loop_replay = None;
        // A profiling phase retains its pre-t* plans only so a warmup handoff
        // can rebuild from them, and a handoff can only come from a warmup
        // phase in this same run.
        let has_warmup_phase = phases.iter().any(|phase| phase.common().is_warmup());
        for (phase_index, phase) in phases.iter().enumerate() {
            // Fresh source coordinates belong to this phase, not to however
            // many roots an earlier timing-bounded phase happened to consume.
            // Live warmup handoffs retain their explicit instance/wire identity.
            // Fresh source names include the phase, and report ordinals restart
            // too: published session_num must not depend on excluded warmup.
            let trace_instances =
                trace_instance_sequence_for_partition(partition)?.in_phase(phase_index);
            let report_sessions = GraphReportSessionSequence::new(partition);
            let profiling_idx = if phase.common().exclude_from_results {
                None
            } else {
                let index = profiling_index;
                profiling_index += 1;
                Some(index)
            };
            let recorded_schedule =
                phase_recorded_schedule(&input.metadata.format, phases, phase);
            let recorded_input = recorded_fixed_schedule_input(phase, recorded_schedule, input)?;
            let mut phase = prepare_graph_phase(
                phase_index,
                profiling_idx,
                phase,
                recorded_schedule,
                benchmark_id,
                artifact_dir,
                recorded_input.as_ref().unwrap_or(input),
                clock.clone(),
                run_utc_anchor,
                rng_root,
                t_star,
                trace_instances.clone(),
                report_sessions.clone(),
                session_slots.clone(),
                backends,
                on_failure,
                Some(dag_child_stops[phase_index].clone()),
                controller_lane.as_ref(),
                has_warmup_phase,
                partition,
                &mut local_loop_replay,
            )?;
            // Records take their exported phase identity from here: a
            // synthesized phase carries no authored index or name.
            phase.phase_identity.authored_phase_index = authored_origin(phase_index);
            if let Some(pressure) = &mut phase.pressure {
                pressure.identity_scope = aiperf_core::dispatch::identity::IdentityScope {
                    // Shared identity explicitly defines seedless identity as zero.
                    seed: rng_root.seed().unwrap_or_default(),
                    phase: format!("{phase_index}:{}:pressure", phase.phase_identity.phase_name),
                    // Each pressure draw adds its local lane to this group base.
                    lane: aiperf_core::dispatch::identity::absolute_lane(
                        partition.map_or(0, |partition| partition.worker_group_id()),
                        0,
                    ),
                    mint: pressure_identity_mint.clone(),
                };
            }
            prepared.push(phase);
        }

        let allocation =
            uniform_prepared_graph_allocation(prepared.iter().map(|phase| phase.allocation))?;

        let captured = Rc::new(RefCell::new(Vec::new()));
        let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));
        let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
        let measured = Rc::new(GraphMeasuredTraceCells::default());
        let branch_tally = Rc::new(RefCell::new(None));
        let placements: Vec<Rc<dyn TracePlacement>> = prepared
            .iter()
            .map(|phase| phase.placement.clone() as Rc<dyn TracePlacement>)
            .collect();
        // The census clock is retained before the runner factory takes `clock`:
        // both publication points still need it after that move.
        let census_clock = clock.clone();
        let admission_root = if let Some(publication) = &memory {
            // Admission census: backends are prepared and worker threads are
            // spawned, but no trace has been admitted, so live sinks legitimately
            // do not exist yet.
            Some(
                publish_graph_memory_inventory(
                    &publication.sink,
                    MemoryInventoryPointV2::Admission,
                    input,
                    &placements,
                    &census_clock,
                )
                .await,
            )
        } else {
            None
        };
        // The on-demand census's placement snapshot is cloned before the
        // execution factory takes `placements` by value.
        let census_placements = Rc::new(placements.clone());
        // Ordinary local full passes carry their post-warmup cursor through the
        // handoff set. Controller-owned passes instead use the run-global draw
        // base. Directive and fixed-schedule warmups do not contribute an
        // ordinary sampler cursor and retain their separate admission rules.
        let ordinary_full_pass_warmups =
            ordinary_full_pass_warmup_indices(phases, controller_lane.is_some());
        bind_required_graph_handoffs(&mut prepared, &ordinary_full_pass_warmups)?;
        let prepared = prepared
            .into_iter()
            .zip(&phase_configs)
            .map(|(phase, config)| (config.phase_index, phase))
            .collect::<HashMap<_, _>>();
        // Side-channel telemetry producers are barrier-synchronized, not per-token,
        // so the graph runtime drives them through the shared phase-sidecar seam the
        // scheduled runtime uses: start before issuance, finish after drain.
        let sidecars = phase_configs
            .iter()
            .zip(phase_sidecars)
            .map(|(config, sidecars)| (config.phase_index, sidecars))
            .collect::<HashMap<_, _>>();
        let warmup_failed_trace_ids = Rc::new(RefCell::new(Vec::new()));
        let warmup_lane_ledger: Rc<RefCell<Option<Rc<GraphLaneLedger>>>> =
            Rc::new(RefCell::new(None));
        // Warmup stashes this consume-once handoff at teardown; the first profiling
        // phase pops and clears it. Ordinary runs without a following full pass leave it empty.
        let warmup_handoff: Rc<RefCell<Option<GraphWarmupHandoff>>> = Rc::new(RefCell::new(None));
        let completions = Rc::new(RefCell::new(BTreeMap::new()));
        let execution_factory: Rc<dyn PhaseExecutionFactory> =
            Rc::new(GraphPhaseExecutionFactory {
                phases: RefCell::new(prepared),
                completions: completions.clone(),
                sidecars: RefCell::new(sidecars),
                placements,
                captured: captured.clone(),
                supplement: supplement.clone(),
                terminal_callback,
                record_callback,
                outcome: outcome.clone(),
                measured: measured.clone(),
                warmup_failed_trace_ids: warmup_failed_trace_ids.clone(),
                warmup_lane_ledger: warmup_lane_ledger.clone(),
                warmup_handoff: warmup_handoff.clone(),
                ordinary_full_pass_warmups,
                branch_tally: branch_tally.clone(),
            });
        // Preserve deterministic offline execution by arming SIGINT/SIGTERM
        // listeners only under a wall clock; capture the axis before moving the
        // clock into the runner factory.
        let clock_is_virtual = clock.is_virtual();
        // An on-demand census request cell wraps the phase observer: each request
        // runs one census on this reactor at the next phase observation point.
        // The outer run owner retains its task cell so error cleanup also joins
        // any census task holding a placement before inspecting worker handoffs.
        // The final publication's pending-request consume reuses the admission
        // root census rather than re-walking the sealed bundle.
        let final_admission_root = admission_root.clone();
        let phase_observer = match (&memory, admission_root) {
            (Some(publication), Some(root)) => match &publication.on_demand {
                Some(trigger) => {
                    // The cell arms exactly when the census observer exists: a
                    // control command on an unarmed cell (non-graph engine,
                    // virtual clock, no live channel) rejects as unavailable
                    // rather than being accepted and never observed.
                    trigger.arm();
                    Rc::new(OnDemandCensusObserver {
                        delegate: phase_observer,
                        trigger: trigger.clone(),
                        sink: publication.sink.clone(),
                        placements: census_placements.clone(),
                        clock: census_clock.clone(),
                        admission_root: root,
                        in_flight: census_in_flight.clone(),
                    }) as Rc<dyn PhaseObserver>
                }
                None => phase_observer,
            },
            _ => phase_observer,
        };
        let terminal_observer = Rc::new(GraphTerminalPhaseObserver {
            delegate: phase_observer,
            phase_count: phase_configs.len(),
            terminal: RefCell::new(BTreeMap::new()),
        });
        let phase_observer: Rc<dyn PhaseObserver> = terminal_observer.clone();
        let mut runner_factory =
            ClockPhaseRunnerFactory::new(clock, phase_observer.clone(), execution_factory)
                .with_run_state_mirrors(run_state_mirrors);
        if partition.is_some() {
            runner_factory = runner_factory.without_progress_stall();
        }
        let runner_factory = Rc::new(runner_factory);
        let orchestrator =
            ClockPhaseOrchestrator::new(phase_configs, runner_factory, phase_observer)?;
        // Warmup failures take precedence over phase errors and abort profiling with
        // the structured `trajectory_warmup_failed` envelope.
        let run_result = crate::timing::drive_phases_with_cancellation(
            orchestrator.clone(),
            clock_is_virtual,
            cancellation,
        )
        .await;
        let warmup_failures = std::mem::take(&mut *warmup_failed_trace_ids.borrow_mut());
        if !warmup_failures.is_empty() {
            return Err(trajectory_warmup_failed_error(&warmup_failures));
        }
        // Threshold and progress-stall failures abort the whole run, not just the
        // phase that detected them: the orchestrator already stopped later phases from
        // starting, so surface that as a hard failure instead of silently
        // returning only the phases that ran.
        if let Some(reason) = orchestrator.abort_reason() {
            return Err(crate::scheduled_phase::runtime::profile_cancel_abort_error(
                &reason,
            ));
        }
        let (phase_stats, execution_error) = match run_result {
            Ok(stats) => (stats, None),
            Err(error) => {
                let Some((stats, phase_index)) =
                    terminal_observer.partial_stats(&error, &completions.borrow())
                else {
                    return Err(error.into());
                };
                (stats, Some((anyhow::Error::new(error), phase_index)))
            }
        };
        if let Some(publication) = &memory
            && execution_error.is_none()
        {
            // Drain an in-flight on-demand census before the final publication so
            // the two never race or interleave. The cell borrow is released before
            // the await.
            let in_flight = census_in_flight.borrow_mut().take();
            if let Some(handle) = in_flight {
                let _ = handle.await;
            }
            // A request accepted but not yet observed by a phase callback still
            // gets its census, ahead of the final publication.
            if let Some(trigger) = &publication.on_demand
                && trigger.take()
                && let Some(root) = final_admission_root.clone()
            {
                publish_graph_on_demand_census(
                    &publication.sink,
                    &census_placements,
                    root,
                    &census_clock,
                )
                .await;
            }
            // Final census: every phase is terminal and drained, so active maps
            // are empty by construction; no census is published on the abort or
            // error paths above (failure dominates, no half-state claims).
            publish_graph_memory_inventory(
                &publication.sink,
                MemoryInventoryPointV2::Final,
                input,
                &census_placements,
                &census_clock,
            )
            .await;
        }

        // Runner diagnostics, seamless waiters and the cancellation listener have
        // released their execution owners. Drop the remaining placement handles
        // (joining threaded workers) before inspecting their terminal handoffs.
        // The census checks this ordering without parking the coordinator reactor.
        drop(orchestrator);
        drop(census_placements);

        let measured = measured.snapshot();
        // Trial-local containment admits partial failure: a run that completes
        // some measured traces and loses others to tool-environment start/exec
        // failures finishes with both denominators reported. A run whose every
        // measured trace failed trial-locally measured nothing, and returning
        // success there would report an empty run as healthy with only warn
        // lines for evidence — containment yields to a visible run failure.
        ensure_measured_progress(measured)?;

        let mut captured = std::mem::take(&mut *captured.borrow_mut());
        captured.sort_by(|left, right| {
            left.record
                .ingest
                .start_ns
                .cmp(&right.record.ingest.start_ns)
                .then_with(|| left.record.uuid.cmp(&right.record.uuid))
        });
        for (request_index, captured_record) in captured.iter_mut().enumerate() {
            captured_record.record.ingest.request_index = Some(request_index);
        }
        let record_trace_ids = captured
            .iter()
            .map(|captured_record| {
                (
                    captured_record.record.uuid,
                    captured_record.trace_id.clone(),
                )
            })
            .collect();
        let captured = captured
            .into_iter()
            .map(|captured_record| captured_record.record)
            .collect();
        let workload = std::mem::take(&mut *outcome.borrow_mut());
        let supplement = std::mem::take(&mut *supplement.borrow_mut());
        // DAG runs only: a branch tally exists iff a profiling trace emitted one.
        // Workload admissions/completions count request-bearing traces, not the
        // request-free orchestrator graph instances owned by these two fields.
        let branch_stats = finish_branch_stats(&branch_tally);
        let output = GraphPhaseRunOutput {
            allocation,
            captured,
            record_trace_ids,
            phases: phase_stats,
            workload,
            measured,
            branch_stats,
            supplement,
        };
        match execution_error {
            Some((source, phase_index)) => Err(anyhow::Error::new(GraphPhaseRunFailure {
                source,
                phase_index,
                partial: Box::new(output),
            })),
            None => Ok(output),
        }
    }
    .await;
    // Every inner execution holder has dropped, on failure as well as success.
    // An on-demand census task may still own a placement independently.
    let in_flight = census_in_flight.borrow_mut().take();
    if let Some(handle) = in_flight {
        let _ = handle.await;
    }
    execution
}

/// Take the accumulated branch tally without replacing request-free orchestrator
/// counters with request-bearing trace workload totals. Current DAG inputs leave
/// those counters at their zero defaults; preserving the tally also keeps their
/// ownership with the orchestrator-spine implementation when that lands.
fn finish_branch_stats(branch_tally: &RefCell<Option<BranchStats>>) -> Option<BranchStats> {
    branch_tally.borrow_mut().take()
}

/// The containment boundary for terminal trace accounting: partial
/// trial-local failure is the recorded contract, but a run where zero
/// measured traces completed while at least one failed trial-locally
/// produced no measurements and must fail visibly instead of exiting
/// successfully with warn-only diagnostics. Runs with no trial-local
/// failures (clean, cancelled, or already run-fatal) are untouched.
fn ensure_measured_progress(measured: GraphMeasuredTraceTotals) -> Result<()> {
    ensure!(
        measured.completed > 0 || measured.trial_local_failed == 0,
        "graph run measured nothing: all {} measured trace(s) failed attempt-locally \
         at tool-environment start/exec",
        measured.trial_local_failed
    );
    Ok(())
}

/// Build the `trajectory_warmup_failed` execution envelope with failed trace IDs.
fn trajectory_warmup_failed_error(failed_trace_ids: &[String]) -> anyhow::Error {
    let message = format!(
        "Trajectory warmup failed for {} trace(s): {}. Run aborted to preserve metrics integrity.",
        failed_trace_ids.len(),
        failed_trace_ids.join(", ")
    );
    match crate::prepared_run::PreparedRunFailure::new(
        FailureStageV2::Execution,
        "trajectory_warmup_failed",
        message,
    ) {
        Ok(failure) => anyhow::Error::new(failure),
        Err(error) => error,
    }
}

/// Env switch that logs the `prepare_graph_phase` decomposition.
///
/// Phase preparation is one opaque step in the load record, so attributing its
/// cost needs per-step elapsed values. The switch is off by default and reads
/// only the injected clock, so a run that does not set it is unchanged.
const GRAPH_PREP_TIMING_ENV: &str = "AIPERF_GRAPH_PREP_TIMING";

/// Count the nonempty roots a full-pass phase can execute after its t* split.
/// Controller admission uses this same phase-effective population as the worker.
pub fn full_pass_sampleable_root_count(
    input: &GraphInputBundle,
    phase: &PhaseSpec,
    t_star: TStarWindow,
) -> Result<usize> {
    let programs = phase_programs(input, phase.common().is_warmup());
    let count = if programs
        .iter()
        .all(|program| GraphTraceProgram::is_static_graph_program(program))
    {
        let plans = static_graph_plans(&programs)?;
        apply_tstar_split(&plans, phase, t_star)
            .into_iter()
            .filter(|plan| !plan.graph.nodes.is_empty())
            .count()
    } else if programs
        .iter()
        .all(|program| program.driver.kind == "recorded_replay")
    {
        recorded_replay_programs(&programs)?.len()
    } else {
        bail!("graph sessions: all requires a statically loaded finite graph corpus");
    };
    ensure!(
        count > 0,
        "graph sessions: all requires at least one nonempty sampleable root after t* filtering"
    );
    Ok(count)
}

/// Whether the input selects actual t* trajectory sampling rather than only
/// the recycle order used by bounded and full-pass phases.
fn has_authored_t_star_sampling(window: &TStarWindow) -> bool {
    window.start_min_ratio != 0.0 || window.start_max_ratio != 0.0 || window.random_seed != 0
}

/// Admit the `fixed_schedule` phases of a graph run over `input`.
///
/// Every fixed schedule, warmup included, needs a format whose recorded starts
/// it can honour; otherwise the executor anchors each node to its ready
/// instant and replays the wrong timeline. A warmup fixed schedule over
/// `dag_jsonl` is refused as well ([`refuse_dag_warmup_fixed_schedule`]), and
/// each profiling fixed schedule over `dag_jsonl` must be replayable at its own
/// `auto_offset` (untimed roots, delay-only turns and recorded offsets the
/// graph clock cannot hold are refused). Runtime admission and prepared-bundle
/// execution share this one gate, and both call it before any placement or
/// backend is built, so phase preparation never discovers these refusals.
///
/// # Errors
/// Returns the format refusal, the dag_jsonl warmup refusal, or the
/// `check_dag_fixed_schedule_timing` refusal.
pub fn admit_graph_fixed_schedule(input: &GraphInputBundle, phases: &[PhaseSpec]) -> Result<()> {
    let format = input.metadata.format.as_str();
    admit_fixed_schedule_format(format, phases)?;
    if format == "dag_jsonl" {
        for phase in phases {
            if let PhaseSpec::FixedSchedule { auto_offset, .. } = phase {
                crate::input::graph_input::recorded_schedule::check_dag_fixed_schedule_timing(
                    input,
                    *auto_offset,
                )?;
            }
        }
    }
    Ok(())
}

/// The format half of [`admit_graph_fixed_schedule`].
fn admit_fixed_schedule_format(format: &str, phases: &[PhaseSpec]) -> Result<()> {
    if phases
        .iter()
        .any(|phase| matches!(phase, PhaseSpec::FixedSchedule { .. }))
    {
        ensure!(
            aiperf_core::config::model::workload_kind::format_honours_fixed_schedule(format),
            "graph fixed_schedule requires a format whose recorded starts are \
             absolute (weka_trace, tracelab, or a timestamped dag_jsonl); \
             {format:?} cannot honor a recorded timeline"
        );
    }
    refuse_dag_warmup_fixed_schedule(format, phases)
}

/// Refuse a warmup `fixed_schedule` over `dag_jsonl`.
///
/// Only a profiling fixed schedule replays a `dag_jsonl` recorded timeline; a
/// warmup keeps the timestamps inert, so a warmup authored as a fixed schedule
/// would run untimed under a fixed-schedule name. Runtime admission, prepared
/// bundle execution and phase preparation share this one refusal.
///
/// # Errors
/// Returns [`aiperf_core::config::validate::DAG_WARMUP_FIXED_SCHEDULE_REFUSAL`].
pub fn refuse_dag_warmup_fixed_schedule(format: &str, phases: &[PhaseSpec]) -> Result<()> {
    ensure!(
        format != "dag_jsonl"
            || !phases.iter().any(|phase| {
                matches!(phase, PhaseSpec::FixedSchedule { .. }) && phase.common().is_warmup()
            }),
        aiperf_core::config::validate::DAG_WARMUP_FIXED_SCHEDULE_REFUSAL
    );
    Ok(())
}

/// The recorded schedule `phase` of a graph run over `format` replays,
/// computed once per phase and handed to both its workload and its executors.
///
/// A warmup phase never replays one: the oracle scopes the recorded floor and
/// the inert `--ignore-trace-delays` to profiling. `weka_trace`/`tracelab`
/// offsets are relative to each trace's own origin, and the oracle keys their
/// fixed-schedule behaviour off the run (`_ignore_trace_delays_effective`: any
/// profiling phase is a fixed schedule), so every profiling phase of such a run
/// replays [`RecordedSchedule::TraceOrigin`]. A timestamped `dag_jsonl` replays
/// [`RecordedSchedule::PhaseOrigin`] inside its own profiling fixed-schedule
/// phase alone, whose input carries the phase-relative floors; any other phase
/// of that run keeps the timestamps inert.
pub(crate) fn phase_recorded_schedule(
    format: &str,
    phases: &[PhaseSpec],
    phase: &PhaseSpec,
) -> RecordedSchedule {
    let is_profiling_fixed_schedule = |phase: &PhaseSpec| {
        matches!(phase, PhaseSpec::FixedSchedule { .. }) && !phase.common().is_warmup()
    };
    if phase.common().is_warmup() {
        RecordedSchedule::Off
    } else if aiperf_core::config::model::workload_kind::format_honours_absolute_start_offsets(
        format,
    ) {
        if phases.iter().any(is_profiling_fixed_schedule) {
            RecordedSchedule::TraceOrigin
        } else {
            RecordedSchedule::Off
        }
    } else if format == "dag_jsonl" && is_profiling_fixed_schedule(phase) {
        RecordedSchedule::PhaseOrigin
    } else {
        RecordedSchedule::Off
    }
}

/// The input a phase replaying [`RecordedSchedule::PhaseOrigin`] uses instead
/// of the run's shared `input`: the timestamped `dag_jsonl` corpus stamped
/// with its recorded instants as per-node floors, anchored at this phase's own
/// `auto_offset`. `None` for every other phase, so a warmup or ordinary phase
/// of the same run keeps the corpus timestamps inert.
fn recorded_fixed_schedule_input(
    phase: &PhaseSpec,
    recorded_schedule: RecordedSchedule,
    input: &GraphInputBundle,
) -> Result<Option<GraphInputBundle>> {
    refuse_dag_warmup_fixed_schedule(&input.metadata.format, std::slice::from_ref(phase))?;
    match phase {
        PhaseSpec::FixedSchedule { auto_offset, .. }
            if recorded_schedule == RecordedSchedule::PhaseOrigin =>
        {
            crate::input::graph_input::recorded_schedule::anchor_dag_fixed_schedule(
                input,
                *auto_offset,
            )
            .map(Some)
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_graph_phase(
    phase_index: usize,
    profiling_index: Option<usize>,
    phase: &PhaseSpec,
    recorded_schedule: RecordedSchedule,
    benchmark_id: &str,
    artifact_dir: &Path,
    input: &GraphInputBundle,
    clock: Rc<dyn Clock>,
    run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    rng_root: RngRoot,
    t_star: TStarWindow,
    trace_instances: GraphTraceInstanceSequence,
    report_sessions: GraphReportSessionSequence,
    session_slots: Option<Rc<SlotPool>>,
    backends: &dyn GraphPhaseBackendFactory,
    on_failure: OnFailure,
    dag_child_stop: Option<DagChildStopConfig>,
    controller_lane: Option<&ControllerGraphLane>,
    // Whether the run authored any warmup phase. A profiling phase retains its
    // pre-`t*` plans only so a warmup handoff can rebuild from them; with no
    // warmup phase in the run that handoff can never arrive, so the plans are
    // not retained and the split consumes the only copy.
    has_warmup_phase: bool,
    partition: Option<ModuloWorkerGroupPartition>,
    local_loop_replay: &mut Option<Rc<LoopReplay>>,
) -> Result<PreparedGraphPhase> {
    let wire_phase =
        u32::try_from(phase_index).context("graph phase index exceeds the wire phase index")?;
    // Loop primers are real controller-routed graph work, not a local warmup
    // directive: the controller must place them before it opens profiling.
    let warmup_directive = controller_lane.is_some()
        && backends.loop_plan().is_none()
        && is_graph_warmup_directive(phase.common());
    let control_gate =
        controller_lane.map(|lane| lane.phase_control(wire_phase, clock.clone(), warmup_directive));
    let controller_phase_lane =
        controller_lane
            .filter(|_| !warmup_directive)
            .map(|lane| ControllerGraphPhaseLane {
                lane,
                phase_index: wire_phase,
                profiling: !phase.common().is_warmup(),
            });
    let phase_rng_index = u64::try_from(phase_index).context("graph phase index exceeds u64")?;
    let phase_rng = rng_root.derive_indexed_root(namespace::GRAPH_PHASE, phase_rng_index);
    let common = phase.common();
    let prep_timing = aiperf_core::env::read_raw_os(GRAPH_PREP_TIMING_ENV).is_some();
    // The injected clock is virtual under `--dry-run-clock sim`, so it cannot
    // time a real preparation; the diagnostic reads a monotonic wall anchor
    // instead, and only when the switch is set.
    let prep_anchor = prep_timing.then(aiperf_core::clock::RealClockAnchor::now);
    let mut prep_mark_ns = prep_anchor.as_ref().map_or(0, |anchor| anchor.now_ns());
    // Diagnostic only: `prep_phase!` logs the elapsed time of one preparation
    // step under `AIPERF_GRAPH_PREP_TIMING`.
    macro_rules! prep_phase {
        ($label:expr) => {
            if let Some(anchor) = prep_anchor.as_ref() {
                let now_ns = anchor.now_ns();
                tracing::info!(
                    phase = $label,
                    elapsed_ns = now_ns.saturating_sub(prep_mark_ns),
                    roots = input.programs.len(),
                    "graph phase preparation timing"
                );
                prep_mark_ns = now_ns;
            }
        };
    }
    let request_budget = dag_child_stop
        .as_ref()
        .and_then(|stop| stop.request_budget.clone());
    let source_request_limit = if request_budget.is_some() {
        None
    } else {
        common.requests
    };
    let controller_full_pass_start =
        if controller_phase_lane.is_some() && common.sessions.is_some_and(PhaseSessions::is_all) {
            let bases = aiperf_core::model::distributed::phase_draw_bases_from_env();
            let base = bases.get(&common.name).copied().ok_or_else(|| {
                anyhow!(
                    "centralized graph full pass phase {:?} has no controller-authored draw base",
                    common.name
                )
            })?;
            Some(base as u64)
        } else {
            None
        };
    let one_pass =
        common.sessions.is_none() && common.requests.is_none() && common.duration.is_none();
    let lane_prime = is_lane_prime_warmup(common, t_star);
    // A source that plans a separate warmup tree set marks its programs with the
    // phase role they belong to. This phase runs the programs whose role matches
    // its own; every other source leaves every program unmarked, so each phase
    // still sees the whole corpus.
    let programs = phase_programs(input, common.is_warmup());
    prep_phase!("phase_select");
    let all_static = programs
        .iter()
        .all(|program| GraphTraceProgram::is_static_graph_program(program));
    let all_recorded_replay = programs
        .iter()
        .all(|program| program.driver.kind == "recorded_replay");
    // A source-paced stream profile carries its closed-loop facts on each
    // root's driver; the anchor board carries node terminals back to it. A
    // lazily planned stream has no lowered roots yet, so its factory is what
    // makes the phase a stream phase.
    let lazy_source = backends.lazy_trace_source();
    let stream_board = (matches!(phase, PhaseSpec::SourcePaced { .. })
        && (lazy_source.is_some()
            || programs
                .iter()
                .any(|program| program.driver.stream_start().is_some())))
    .then(StreamAnchorBoard::new);
    prep_phase!("classify");
    let loop_replay = match backends.loop_plan() {
        Some(plan) => {
            ensure!(
                matches!(phase, PhaseSpec::Concurrency { .. })
                    && phase.concurrency() == Some(plan.lanes().len()),
                "the agentperf-v2 loop runs concurrency phases with one slot per loop lane \
                 ({} lanes); graph phase {phase_index} does not match",
                plan.lanes().len()
            );
            if common.is_warmup() {
                ensure!(
                    common.requests
                        == (plan.primer_requests() > 0).then_some(plan.primer_requests() as u64)
                        && common.sessions.is_none()
                        && common.duration.is_none(),
                    "the agentperf-v2 warmup (graph phase {phase_index}) dispatches exactly its {} \
                     primers and drains them; it authors requests {:?}, sessions {:?}, duration {:?}",
                    plan.primer_requests(),
                    common.requests,
                    common.sessions,
                    common.duration
                );
            } else {
                ensure!(
                    common.requests.is_none()
                        && common.sessions.is_none()
                        && request_budget.is_none(),
                    "the agentperf-v2 loop ends when every lane has finished its slice; a request or \
                     session count cannot bound graph phase {phase_index}"
                );
            }
            // Under controller-owned routing the controller runs the lane
            // driver and this worker group executes the lane instances it is
            // handed; an autonomous worker-group partition would replay lanes
            // it cannot see.
            ensure!(
                controller_phase_lane.is_some() || partition.is_none(),
                "the agentperf-v2 loop does not support independent distributed worker groups; \
                 use centralized dispatch or a single-process run"
            );
            ensure!(
                lazy_source.is_none() && !has_authored_t_star_sampling(&t_star),
                "the agentperf-v2 loop places lanes itself and cannot combine with t* sampling \
                 or a lazily planned source"
            );
            Some(match controller_phase_lane {
                Some(binding) => LoopDriver::Controller(Rc::new(
                    crate::graph::credit_work::graph_loop::ControllerGraphLoop::new(
                        plan,
                        binding.phase_index,
                        common.is_warmup(),
                        binding.lane.clone(),
                    )?,
                )),
                None if common.is_warmup() => {
                    let driver = Rc::new(LoopReplay::new_warmup(plan, trace_instances.clone()));
                    *local_loop_replay = Some(driver.clone());
                    LoopDriver::Local(driver)
                }
                None => {
                    let warmup = local_loop_replay.take().ok_or_else(|| {
                        anyhow!("the agentperf-v2 profiling phase has no warmup driver")
                    })?;
                    LoopDriver::Local(Rc::new(warmup.for_profiling(plan, trace_instances.clone())))
                }
            })
        }
        None => None,
    };
    let mut recorded_replay_resume_programs = None;
    let (input_plans, session_limit, pressure, source, template_ids, resume_recycle_plans) =
        if let Some(loop_replay) = loop_replay.as_ref() {
            let (source, lanes): (Rc<dyn GraphTraceSource>, usize) = match loop_replay {
                LoopDriver::Local(driver) => (driver.clone(), driver.lane_count()),
                LoopDriver::Controller(driver) => {
                    let binding = controller_phase_lane.ok_or_else(|| {
                        anyhow!("a controller-driven loop phase has no credit lane")
                    })?;
                    (
                        binding.lane.loop_source(
                            driver.clone(),
                            binding.phase_index,
                            binding.profiling,
                        ),
                        driver.lane_count(),
                    )
                }
            };
            tracing::info!(
                phase_index,
                lanes,
                "graph phase {phase_index} replays the agentperf-v2 loop"
            );
            (None, None, None, source, Vec::new(), None)
        } else if let Some(lazy) = lazy_source.as_ref() {
            // A lazily planned phase plans and lowers its own roots; nothing in the
            // bundle describes them, so every up-front transform (t* splitting,
            // cache-pressure recycle, lane priming) is inapplicable.
            ensure!(
                matches!(phase, PhaseSpec::SourcePaced { .. }),
                "a lazily planned graph input can only drive a source_paced phase"
            );
            ensure!(
                controller_phase_lane.is_none(),
                "a source_paced graph phase cannot run on the controller credit lane: its \
             pace is the source's seeded plan, which each worker group drives locally"
            );
            ensure!(
                request_budget.is_none(),
                "a lazily planned stream phase cannot be bounded by a request count \
             (`--request-count` / `requests`): its admission is the source's own plan, \
             so it cannot honour a per-dispatch budget. Author `sessions` or `duration` \
             on this phase instead (`--num-sessions` / `--benchmark-duration` for the \
             profiling phase, the warmup items for a warmup)."
            );
            ensure!(
                t_star == TStarWindow::default(),
                "a lazily planned stream phase does not support t* trajectory splitting"
            );
            let board = stream_board
                .clone()
                .context("a lazily planned stream phase needs an anchor board")?;
            ensure!(
                !common.sessions.is_some_and(PhaseSessions::is_all),
                "sessions: all requires a statically loaded finite graph corpus"
            );
            let session_limit = common.sessions.and_then(PhaseSessions::count);
            let source = lazy.build(
                common.is_warmup(),
                clock.clone(),
                board,
                trace_instances.clone(),
                session_limit,
                source_request_limit,
            )?;
            (None, session_limit, None, source, Vec::new(), None)
        } else if all_static {
            let input_plans = static_graph_plans(&programs)?;
            prep_phase!("static_graph_plans");
            // Duplicate trace ids keep their absolute full-corpus occurrence
            // before any empty warmup snapshot is removed below.
            let input_occurrences = pressure_template_occurrences(&input_plans);
            // The pre-t* plans are retained only when something can still read
            // them: a warmup phase builds its pressure recycle from them, and a
            // profiling phase rebuilds from them after a warmup handoff. A run with
            // no warmup phase can never pop that handoff, so retaining them would
            // hold a second full copy of the corpus for nothing — and the split can
            // consume the only copy instead of duplicating it.
            let retain_original_plans = common.is_warmup() || has_warmup_phase;
            let (mut phase_plans, original_plans) = if retain_original_plans {
                (
                    apply_tstar_split(&input_plans, phase, t_star),
                    Some(input_plans),
                )
            } else {
                (apply_tstar_split_into(input_plans, phase, t_star), None)
            };
            prep_phase!("apply_tstar_split");
            // Extended pressure consumes only non-empty warmup snapshots. Pair each
            // snapshot with its original BEFORE filtering so every surviving
            // template keeps its own original graph, t*, and duration. Lane-prime
            // deliberately continues to receive the full original corpus below.
            let (extended_original_plans, extended_original_occurrences) =
                if common.agentic_cache_warmup_duration.is_some() {
                    let mut retained_plans = Vec::new();
                    let mut retained_occurrences = Vec::new();
                    if let Some(originals) = &original_plans {
                        for ((phase_plan, original), occurrence) in phase_plans
                            .iter()
                            .zip(originals.iter())
                            .zip(input_occurrences.iter())
                        {
                            if !phase_plan.graph.nodes.is_empty() {
                                retained_plans.push(original.clone());
                                retained_occurrences.push(*occurrence);
                            }
                        }
                    }
                    (Some(retained_plans), Some(retained_occurrences))
                } else {
                    (None, None)
                };
            // Drop any trace whose t*-snapshot is empty: a warmup prime sampled past the
            // trace's last turn, or a profiling chop that keeps nothing, yields a zero-node
            // graph. Admitting one records a "no dispatchable nodes" failure and — worse —
            // leaves a one-pass phase's session drain waiting on a session that never
            // dispatches, deadlocking the phase. The corpus draw and the one-pass session
            // bound below therefore count only the non-empty snapshots.
            phase_plans.retain(|plan| !plan.graph.nodes.is_empty());
            prep_phase!("retain_roots");
            // Lane-prime bounds sessions to concurrency (N in-flight lanes). Unbound
            // one-pass without an active t* window still covers the non-empty corpus once.
            //
            // A recorded fixed schedule owns its arrival plan: every root replays
            // once, and an authored `--benchmark-duration`/`--request-count` is a
            // sending cutoff, not a recycle trigger. Without this a duration-bounded
            // fixed schedule would cycle the corpus (the oracle replays each root
            // once and truncates the gated turn at the cutoff).
            let fixed_schedule = matches!(phase, PhaseSpec::FixedSchedule { .. });
            if common.sessions.is_some_and(PhaseSessions::is_all) {
                let strategy = match t_star.sampling_strategy {
                    GraphSamplingStrategy::Sequential => "sequential",
                    GraphSamplingStrategy::Shuffle => "shuffle",
                    GraphSamplingStrategy::Random => "random",
                };
                ensure!(
                    crate::dataset::sampler::supports_full_pass_sampling(strategy),
                    "graph sessions: all requires sequential or shuffle sampling; random replacement \
                 draws can repeat some roots and skip others"
                );
            }
            let session_limit = if lane_prime {
                let concurrency = phase.concurrency().unwrap_or(1).max(1);
                Some(u64::try_from(concurrency).context("graph concurrency exceeds u64")?)
            } else if one_pass || fixed_schedule {
                Some(u64::try_from(phase_plans.len()).context("graph root count exceeds u64")?)
            } else {
                common
                    .sessions
                    .and_then(|sessions| sessions.resolve(Some(phase_plans.len() as u64)))
            };
            // Cache-pressure recycle (duration) or AgentX lane-prime (unbound + t*).
            let pressure_original_plans = extended_original_plans
                .as_deref()
                .or(original_plans.as_deref());
            let pressure_original_occurrences = extended_original_occurrences
                .as_deref()
                .unwrap_or(&input_occurrences);
            let pressure = match pressure_original_plans {
                Some(original_plans) => build_pressure_recycle(
                    &phase_plans,
                    original_plans,
                    pressure_original_occurrences,
                    phase,
                    common,
                    t_star,
                    trace_instances.clone(),
                )
                .with_context(|| {
                    format!("preparing warmup cache-pressure recycle for phase {phase_index}")
                })?,
                // No retained originals means no warmup phase can drive a recycle,
                // and `build_pressure_recycle` returns `None` for a non-warmup phase.
                None => None,
            };
            prep_phase!("pressure_recycle");
            // A pressure controller owns extended warmup dispatch and may validly
            // have no pre-t* nodes to send. Its ordinary one-pass workload is
            // never started, but phase preparation still constructs one; retain
            // the original roots solely for that inert construction so an empty
            // pressure warmup hands off cleanly to profiling instead of rejecting
            // the whole run before the controller can return.
            let empty_pressure_warmup = pressure.is_some() && phase_plans.is_empty();
            let source_plans = if empty_pressure_warmup {
                // A pressure recycle exists only for a warmup phase, which always
                // retains the original plans.
                original_plans
                    .clone()
                    .context("cache-pressure warmup requires retained original plans")?
            } else {
                phase_plans
            };
            let source_session_limit = if empty_pressure_warmup && one_pass {
                Some(u64::try_from(source_plans.len()).context("graph root count exceeds u64")?)
            } else {
                session_limit
            };
            let template_ids = source_plans
                .iter()
                .map(|plan| plan.trace.id.clone())
                .collect();
            prep_phase!("template_ids");
            let resume_recycle_plans = common
                .sessions
                .is_some_and(PhaseSessions::is_all)
                .then(|| source_plans.clone());
            let source = if matches!(phase, PhaseSpec::SourcePaced { .. }) {
                // A source-paced graph source already planned only this worker
                // group's share (stream slots or arrival indices), so a
                // second residue partition here would drop owned trees. Source-paced
                // phases never run on the controller lane (see
                // `plan_controller_owned_routing`), so this group owns its schedule.
                ensure!(
                    controller_phase_lane.is_none(),
                    "a source_paced graph phase cannot run on the controller credit lane: its \
                 pace is the source's seeded plan, which each worker group drives locally"
                );
                match stream_board.as_ref() {
                    Some(board) => build_stream_paced_source(
                        clock.clone(),
                        input,
                        source_plans,
                        board.clone(),
                        source_session_limit,
                        source_request_limit,
                        trace_instances.clone(),
                    )?,
                    None => {
                        // An arrival schedule is a finite planned tree set started
                        // at each tree's own offset; it is never recycled.
                        let planned = u64::try_from(source_plans.len())
                            .context("graph root count exceeds u64")?;
                        build_graph_trace_source_for_partition(
                            source_plans,
                            Some(source_session_limit.map_or(planned, |limit| limit.min(planned))),
                            source_request_limit,
                            trace_instances.clone(),
                            0,
                            t_star,
                            None,
                        )?
                    }
                }
            } else {
                build_graph_trace_source(
                    source_plans,
                    source_session_limit,
                    source_request_limit,
                    trace_instances.clone(),
                    // Up-front build: no warmup handoff yet, so the corpus draw starts at 0.
                    // A profiling phase that later pops a handoff rebuilds its source with the
                    // resume cursor in `rebuild_resume_workload`.
                    0,
                    controller_full_pass_start,
                    t_star,
                    controller_phase_lane,
                    partition,
                )?
            };
            prep_phase!("source_build");
            (
                original_plans,
                session_limit,
                pressure,
                source,
                template_ids,
                resume_recycle_plans,
            )
        } else if all_recorded_replay {
            ensure!(
                t_star == TStarWindow::default(),
                "recorded replay graph phases do not support t* trajectory splitting"
            );
            ensure!(
                !lane_prime && common.agentic_cache_warmup_duration.is_none(),
                "recorded replay graph phases do not support cache-pressure or lane-prime warmup"
            );
            let programs = recorded_replay_programs(&programs)?;
            prep_phase!("recorded_replay_clone");
            let session_limit = match common
                .sessions
                .and_then(|sessions| sessions.resolve(Some(programs.len() as u64)))
            {
                // An explicit session count bounds (or intentionally cycles) the
                // corpus — the profile path's recorded-replay semantics.
                Some(sessions) => Some(sessions),
                // A recorded corpus is finite: without an explicit session count
                // the limit is the corpus itself, whether or not the phase
                // declared another stop. A validator-required duration/requests
                // bound (the replay command's one-pass config) must never
                // recycle trajectories.
                None => {
                    Some(u64::try_from(programs.len()).context("graph root count exceeds u64")?)
                }
            };
            let template_ids = programs
                .iter()
                .map(|program| program.profiling.trace.id.clone())
                .collect();
            recorded_replay_resume_programs = common
                .sessions
                .is_some_and(PhaseSessions::is_all)
                .then(|| Rc::new(programs.clone()));
            let source = build_graph_program_source(
                programs,
                session_limit,
                source_request_limit,
                trace_instances.clone(),
                0,
                controller_full_pass_start,
                TStarWindow::default(),
                controller_phase_lane,
                partition,
            )?;
            (None, session_limit, None, source, template_ids, None)
        } else {
            bail!("graph phase input must be all static_graph or all recorded_replay programs");
        };
    let source: Rc<dyn GraphTraceSource> =
        match (request_budget.as_ref(), controller_phase_lane) {
            // A loop source owns its exact primer and replay populations and has no
            // static template list for the generic budget wrapper to track. In
            // particular, an empty list must not make WARMUP finish before polling
            // its pending primers.
            (Some(budget), None) if loop_replay.is_none() => Rc::new(
                WireCappedGraphTraceSource::new(source, budget.clone(), template_ids),
            ),
            _ => source,
        };
    prep_phase!("source_wrap");
    let arrival_root = phase_rng.derive_root(namespace::GRAPH_ARRIVAL);
    let intervals = Rc::new(RefCell::new(match phase.request_arrival() {
        Some((pattern, rate, smoothness)) => {
            make_interval_generator(pattern, rate, smoothness, arrival_root)
        }
        None => make_interval_generator(
            aiperf_core::protocol::protocol_dto::ArrivalPattern::ConcurrencyBurst,
            None,
            None,
            arrival_root,
        ),
    }?));
    let arrival: Rc<dyn GraphArrivalPolicy> = match phase {
        _ if controller_phase_lane.is_some() => {
            // The controller owns the renewal frontier. A second local pacer
            // would delay credits at the initial rate after adaptive retargeting.
            Rc::new(ImmediateGraphArrival)
        }
        PhaseSpec::Concurrency { .. } => Rc::new(ImmediateGraphArrival),
        PhaseSpec::Poisson { .. }
        | PhaseSpec::NeymanScott { .. }
        | PhaseSpec::BartlettLewis { .. }
        | PhaseSpec::Cox { .. }
        | PhaseSpec::Gamma { .. }
        | PhaseSpec::Constant { .. } => Rc::new(IntervalGraphArrival::new(intervals.clone())),
        // A stream source paces itself: it yields a root only when that
        // root's slot is free. An arrival schedule starts each tree at its own
        // planned offset from the run start.
        PhaseSpec::SourcePaced { .. } if stream_board.is_some() => Rc::new(ImmediateGraphArrival),
        PhaseSpec::SourcePaced { .. } => Rc::new(ScheduledGraphArrival),
        // A recorded fixed schedule anchors every root at its recorded offset
        // through the graph's absolute start delays, so the phase admits each
        // root immediately and the trace's own timeline paces it.
        PhaseSpec::FixedSchedule { .. } => Rc::new(ImmediateGraphArrival),
        PhaseSpec::UserCentric { .. } | PhaseSpec::AgenticReplay { .. } => {
            bail!("graph phases do not support user_centric or agentic_replay arrival")
        }
    };
    let (events_tx, events_rx) = mpsc::unbounded_channel();
    let event_sink: Arc<dyn GraphExecutionEventSink> =
        Arc::new(ChannelRunnerGraphExecutionEventSink::new(events_tx));
    let event_sink: Arc<dyn GraphExecutionEventSink> = match stream_board {
        Some(board) => Arc::new(StreamAnchorEventSink {
            inner: event_sink,
            board,
        }),
        None => event_sink,
    };
    let adaptive = graph_adaptive_config(phase, benchmark_id, artifact_dir, run_utc_anchor)?;
    let controller_sampler = match (controller_phase_lane, adaptive.as_ref()) {
        (Some(binding), Some(adaptive)) => Some(binding.lane.adaptive_sampler(
            binding.phase_index,
            clock.clone(),
            adaptive.assessment_period_ns,
        )?),
        _ => None,
    };
    let prefill_initial = match (common.prefill_concurrency, adaptive.as_ref()) {
        (Some(limit), _) => Some(limit),
        (None, Some(config))
            if config.control_variable == AdaptiveControlVariable::PrefillConcurrency =>
        {
            Some(integer_adaptive_bound(config.minimum, "prefill minimum")?)
        }
        (None, _) => None,
    };
    let cancellation = common
        .cancellation
        .map(|cancellation| GraphCancellationConfig {
            rate: cancellation.rate,
            delay_seconds: cancellation.delay,
            rng_root: phase_rng.derive_root(namespace::GRAPH_NODE_CANCELLATION),
            phase: if common.is_warmup() {
                crate::timing::Phase::Warmup
            } else {
                crate::timing::Phase::Profiling
            },
        });
    let dag_child_truncations = dag_child_stop
        .as_ref()
        .map(|stop| stop.truncations.clone())
        .unwrap_or_default();
    let backend = backends.prepare_backend(GraphPhaseBackendConfig {
        run_seed: rng_root.seed().unwrap_or(0),
        rng_root,
        phase_index,
        // Controller credits carry phase-local instance ordinals and may move
        // between groups with load. Only autonomous sources own a fixed group
        // namespace (including replay plans whose names are group-local).
        identity_partition: partition.filter(|_| controller_phase_lane.is_none()),
        metrics_phase: metrics_phase(phase)?,
        prefill_concurrency: prefill_initial,
        cancellation,
        events: event_sink.clone(),
        dag_child_stop,
        recorded_schedule,
    })?;
    prep_phase!("backend_prepare");
    let allocation = backend.allocation;
    (|| {
        let placement = Rc::new(ObservedRunnerGraphPlacement::new(
            backend.placement,
            event_sink,
            backend.requires_node_records,
            Some(report_sessions),
        ));
        let failures = Rc::new(GraphPhaseFailures::default());
        if let Some(binding) = controller_phase_lane {
            let maximum = match adaptive.as_ref() {
                Some(config)
                    if config.control_variable == AdaptiveControlVariable::PrefillConcurrency =>
                {
                    Some(
                        u32::try_from(integer_adaptive_bound(
                            config.maximum,
                            "graph prefill maximum",
                        )?)
                        .context("graph node maximum exceeds u32")?,
                    )
                }
                _ => common
                    .prefill_concurrency
                    .map(u32::try_from)
                    .transpose()
                    .context("graph node target exceeds u32")?,
            };
            let partition = partition.unwrap_or_else(ModuloWorkerGroupPartition::direct);
            let maximum = maximum.map(|value| {
                aiperf_core::model::distributed::owned_slot_cap(
                    value,
                    partition.worker_group_id(),
                    partition.worker_group_count(),
                )
            });
            binding
                .lane
                .bind_node_target(wire_phase, placement.clone(), maximum);
        }
        let controller: Rc<dyn ScheduledPhaseController> = if controller_phase_lane.is_some() {
            Rc::new(crate::scheduled_phase::NoopScheduledPhaseController)
        } else {
            graph_ramp_controller(
                phase,
                clock.clone(),
                intervals.clone(),
                session_slots.clone(),
                placement.clone(),
                phase_rng,
                failures.clone(),
            )?
        };
        // `Abort` latches the run; `Continue` keeps admitting unrelated roots.
        // A request-only replay's first failure also cancels its in-flight
        // calls: its calls are independent, so no peer outcome is owed.
        let run_failure: Rc<dyn RunFailurePolicy> = match on_failure {
            OnFailure::Abort if input.is_request_replay() => {
                Rc::new(FailFastRunFailurePolicy::cancelling_inflight())
            }
            OnFailure::Abort => Rc::new(FailFastRunFailurePolicy::default()),
            OnFailure::Continue => Rc::new(ContinueRunFailurePolicy),
        };
        // A controller-owned adaptive concurrency limit counts whole trace sessions.
        // A worker-local fixed pool must not prevent a raised global limit taking effect.
        let uses_admission =
            graph_phase_uses_session_admission(phase) && controller_phase_lane.is_none();
        let is_warmup = common.is_warmup();
        // The frontier-resume ingredients are shared (`Rc` clones) with the workload
        // built here; only a non-warmup phase that later pops a warmup handoff
        // rebuilds its source, so the arrival/run-failure objects are never used by
        // two live workloads at once (the discarded prepared workload is dropped).
        // Under controller ownership, the credit source wraps the worker-owned
        // frontier stream rather than replacing the control lane. Only the ticket
        // budget is global; warmed cache identities remain with their owning worker.
        let resume = (!is_warmup)
            .then_some((input_plans, recorded_replay_resume_programs))
            .filter(|(input_plans, recorded_programs)| {
                input_plans.is_some() || recorded_programs.is_some()
            })
            .map(|(input_plans, recorded_replay_programs)| ProfilingResume {
                original_plans: Rc::new(input_plans.unwrap_or_default()),
                recorded_replay_programs,
                filtered_plans: resume_recycle_plans.map(Rc::new),
                phase: phase.clone(),
                recorded_schedule,
                t_star,
                session_limit,
                request_limit: source_request_limit,
                request_budget: request_budget.clone(),
                trace_instances,
                arrival: arrival.clone(),
                run_failure: run_failure.clone(),
                uses_admission,
                session_slots: session_slots.clone(),
                clock: clock.clone(),
                partition,
                controller_full_pass_start,
                controller_binding: controller_phase_lane
                    .map(|binding| (binding.lane.clone(), binding.phase_index)),
            });
        prep_phase!("pre_assemble");
        // `assemble_graph_workload` takes the clock by value, so the final step
        // is timed from the retained anchor rather than through `prep_phase!`.
        let assemble_mark_ns = prep_anchor.as_ref().map_or(0, |anchor| anchor.now_ns());
        let workload = assemble_graph_workload(
            clock,
            source,
            placement.clone(),
            arrival,
            run_failure,
            recorded_schedule,
            uses_admission,
            session_slots.clone(),
            controller_phase_lane.map(|binding| binding.lane.completion_reporter()),
        )?;
        // Execution returns belong to every controller-owned phase, not only
        // adaptive phases with a sampler. Failure can stop the source pump
        // before it submits the retained terminal, so finalization drains it.
        let credit_drain = controller_phase_lane.map(|binding| binding.lane.clone());
        if let Some(anchor) = prep_anchor.as_ref() {
            tracing::info!(
                phase = "assemble_workload",
                elapsed_ns = anchor.now_ns().saturating_sub(assemble_mark_ns),
                roots = input.programs.len(),
                "graph phase preparation timing"
            );
        }
        // The last `prep_phase!` assignment is not read again; consume it so the
        // warnings-denied build stays clean.
        let _ = prep_mark_ns;
        Ok(PreparedGraphPhase {
            allocation,
            phase_identity: phase_identity_from_spec(
                phase,
                phase_index,
                Some(phase_index),
                profiling_index,
            ),
            workload,
            placement,
            events: events_rx,
            intervals,
            session_slots,
            prefill_initial,
            controller,
            failures,
            adaptive,
            controller_sampler,
            control_gate,
            warmup_directive,
            credit_drain,
            is_warmup,
            // The phase *type*, not its recorded schedule: only a
            // fixed-schedule phase marks sending complete at admission and so
            // needs the authored sending deadline to release join holds.
            fixed_schedule: matches!(phase, PhaseSpec::FixedSchedule { .. }) && !is_warmup,
            pressure,
            resume,
            required_handoff: None,
            dag_child_truncations,
            loop_replay,
        })
    })()
}
// The nine inputs are the independent facts one phase's source is built from
// (programs, both limits, the instance sequence, the ordinal, the controller's
// full-pass start, the t* window, the controller lane and the partition); they
// are passed once each from the three lowering paths and have no natural
// grouping.
#[allow(clippy::too_many_arguments)]
fn build_graph_program_source(
    programs: Vec<GraphTraceProgram>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    trace_instances: GraphTraceInstanceSequence,
    start_ordinal: u64,
    controller_full_pass_start: Option<u64>,
    t_star: TStarWindow,
    controller: Option<ControllerGraphPhaseLane<'_>>,
    partition: Option<ModuloWorkerGroupPartition>,
) -> Result<Rc<dyn GraphTraceSource>> {
    if let Some(controller) = controller {
        tracing::info!(
            phase = controller.phase_index,
            templates = programs.len(),
            "graph phase executing controller-issued credits instead of its own trace partition"
        );
        return Ok(controller.lane.trace_source(
            programs,
            t_star.recycle_draw(),
            controller.phase_index,
            controller_full_pass_start,
            controller.profiling,
        )?);
    }
    let worker_group = partition.unwrap_or_else(ModuloWorkerGroupPartition::direct);
    tracing::info!(
        worker_group_id = worker_group.worker_group_id(),
        worker_groups = worker_group.worker_group_count(),
        templates = programs.len(),
        "graph phase executing worker-local autonomous trace partition"
    );
    build_graph_program_source_for_partition(
        programs,
        session_limit,
        request_limit,
        trace_instances,
        start_ordinal,
        t_star,
        partition,
    )
}

/// One phase's binding to this process's controller credit lane.
#[derive(Clone, Copy)]
struct ControllerGraphPhaseLane<'a> {
    lane: &'a ControllerGraphLane,
    /// Zero-based execution phase index carried by the credit boundary.
    phase_index: u32,
    profiling: bool,
}

/// Build the worker-group-aware trace source for one phase.
#[allow(clippy::too_many_arguments)]
fn build_graph_trace_source(
    plans: Vec<GraphTracePlan>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    trace_instances: GraphTraceInstanceSequence,
    start_ordinal: u64,
    controller_full_pass_start: Option<u64>,
    t_star: TStarWindow,
    controller: Option<ControllerGraphPhaseLane<'_>>,
    partition: Option<ModuloWorkerGroupPartition>,
) -> Result<Rc<dyn GraphTraceSource>> {
    build_graph_program_source(
        plans
            .into_iter()
            .map(GraphTraceProgram::static_graph)
            .collect(),
        session_limit,
        request_limit,
        trace_instances,
        start_ordinal,
        controller_full_pass_start,
        t_star,
        controller,
        partition,
    )
}

/// Feeds each node terminal to the stream anchor board, then forwards it.
///
/// The board releases a stream slot when its in-flight root's anchor node
/// settles, at the settlement's absolute injected-clock time.
struct StreamAnchorEventSink {
    inner: Arc<dyn GraphExecutionEventSink>,
    board: StreamAnchorBoard,
}

impl GraphExecutionEventSink for StreamAnchorEventSink {
    fn emit(&self, event: GraphExecutionEvent) -> Result<(), TraceError> {
        if let GraphExecutionEvent::NodeFinished {
            trace_id,
            node_id: Some(node_id),
            finished,
            ..
        } = &event
        {
            self.board.node_finished(
                trace_id,
                node_id,
                finished
                    .run_origin_ns
                    .saturating_add(finished.settlement.at_ns),
            );
        }
        self.inner.emit(event)
    }
}

/// Assemble a graph workload from resolved phase components.
#[allow(clippy::too_many_arguments)]
fn assemble_graph_workload(
    clock: Rc<dyn Clock>,
    source: Rc<dyn GraphTraceSource>,
    placement: Rc<dyn TracePlacement>,
    arrival: Rc<dyn GraphArrivalPolicy>,
    run_failure: Rc<dyn RunFailurePolicy>,
    recorded_schedule: RecordedSchedule,
    uses_admission: bool,
    session_slots: Option<Rc<SlotPool>>,
    completion_reporter: Option<Rc<dyn GraphTraceCompletionReporter>>,
) -> Result<GraphWorkload> {
    let mut workload = GraphWorkload::new(clock, source, placement)
        .with_arrival(arrival)
        .with_run_failure(run_failure)
        .with_recorded_schedule(recorded_schedule);
    if let Some(reporter) = completion_reporter {
        workload = workload.with_completion_reporter(reporter);
    }
    if uses_admission {
        workload = workload.with_admission(Rc::new(SlotPoolTraceAdmission::new(
            session_slots
                .ok_or_else(|| anyhow!("graph phase requires shared session admission"))?,
        )));
    }
    Ok(workload)
}

/// Inputs required to rebuild profiling at a warmup frontier.
struct ProfilingResume {
    original_plans: Rc<Vec<GraphTracePlan>>,
    /// Authored recorded-replay roots retained for an ordinary full-pass resume.
    recorded_replay_programs: Option<Rc<Vec<GraphTraceProgram>>>,
    /// Nonempty t*-effective roots used by full-pass recycling.
    filtered_plans: Option<Rc<Vec<GraphTracePlan>>>,
    phase: PhaseSpec,
    /// The resumed profiling phase's own recorded schedule, rebound unchanged.
    recorded_schedule: RecordedSchedule,
    t_star: TStarWindow,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    request_budget: Option<GraphRequestBudget>,
    trace_instances: GraphTraceInstanceSequence,
    arrival: Rc<dyn GraphArrivalPolicy>,
    run_failure: Rc<dyn RunFailurePolicy>,
    uses_admission: bool,
    session_slots: Option<Rc<SlotPool>>,
    clock: Rc<dyn Clock>,
    partition: Option<ModuloWorkerGroupPartition>,
    /// Controller-authored run-global draw base for a full pass, if this is one.
    controller_full_pass_start: Option<u64>,
    controller_binding: Option<(ControllerGraphLane, u32)>,
}

/// Continue a recorded-replay full pass at the cursor consumed by its ordinary
/// warmup, preserving the authored replay programs and their metadata.
fn build_recorded_replay_full_pass_resume_source(
    resume: &ProfilingResume,
    programs: Rc<Vec<GraphTraceProgram>>,
    start_ordinal: u64,
) -> Result<Rc<dyn GraphTraceSource>> {
    build_graph_program_source(
        programs.as_ref().clone(),
        resume.session_limit,
        resume.request_limit,
        resume.trace_instances.clone(),
        start_ordinal,
        resume.controller_full_pass_start,
        resume.t_star,
        resume
            .controller_binding
            .as_ref()
            .map(|(lane, phase)| ControllerGraphPhaseLane {
                lane,
                phase_index: *phase,
                profiling: !resume.phase.common().is_warmup(),
            }),
        resume.partition,
    )
}

/// Rebuild profiling with per-lane warmup resumes and continued corpus recycling.
fn rebuild_resume_workload(
    resume: &ProfilingResume,
    placement: Rc<dyn TracePlacement>,
    handoff: &GraphWarmupHandoff,
) -> Result<GraphWorkload> {
    // Session or request limits make resume recycling bounded.
    let recycle_bounded = resume.controller_binding.is_some()
        || resume.session_limit.is_some()
        || resume.request_limit.is_some()
        || resume.request_budget.is_some();

    // Account for cursor positions consumed by fresh-start lanes. An ordinary
    // full-pass handoff has no live lanes: every warmed root completed, so
    // inventing pass-zero prefixes would both replay the wrong roots in
    // partitioned runs and leave them unmatched at the end of the pass.
    let cursor_only_full_pass = resume
        .phase
        .common()
        .sessions
        .is_some_and(PhaseSessions::is_all)
        && handoff.pressure_lane_count == 0
        && handoff.lanes.is_empty();
    let (prefix, fresh_start_draws) = if cursor_only_full_pass {
        (Vec::new(), 0)
    } else {
        build_profiling_resume_lane_plans(
            &resume.original_plans,
            &resume.phase,
            resume.t_star,
            handoff,
            resume.session_limit,
            recycle_bounded,
        )
    };

    // Bounded recycling continues after pressure and fresh-start draws; unbounded
    // profiling starts at zero to cover the corpus once.
    let local_start_ordinal = if recycle_bounded {
        handoff
            .corpus_cursor
            .checked_add(fresh_start_draws)
            .ok_or_else(|| anyhow!("graph resume recycle cursor exceeds u64"))?
    } else {
        0
    };
    let full_pass_requested = resume
        .phase
        .common()
        .sessions
        .is_some_and(PhaseSessions::is_all);
    ensure!(
        !(full_pass_requested
            && !cursor_only_full_pass
            && (resume.controller_binding.is_some() || resume.recorded_replay_programs.is_some())),
        "graph sessions: all after cache-pressure or lane-prime warmup is unsupported for \
         controller-owned or recorded replay; use an ordinary numeric-session warmup without a \
         duration, or single-group autonomous dispatch"
    );
    let recycle_plans = if full_pass_requested {
        resume
            .filtered_plans
            .as_ref()
            .unwrap_or(&resume.original_plans)
            .as_ref()
            .clone()
    } else {
        resume.original_plans.as_ref().clone()
    };
    let source: Rc<dyn GraphTraceSource> = if full_pass_requested
        && let Some(programs) = resume.recorded_replay_programs.as_ref()
    {
        build_recorded_replay_full_pass_resume_source(
            resume,
            programs.clone(),
            local_start_ordinal,
        )?
    } else {
        match &resume.controller_binding {
            Some((lane, phase)) if full_pass_requested => lane.trace_source(
                recycle_plans
                    .into_iter()
                    .map(GraphTraceProgram::static_graph)
                    .collect(),
                resume.t_star.recycle_draw(),
                *phase,
                resume.controller_full_pass_start,
                !resume.phase.common().is_warmup(),
            )?,
            binding => {
                let source: Rc<dyn GraphTraceSource> = Rc::new(LaneResumeGraphTraceSource::new(
                    prefix,
                    recycle_plans,
                    if binding.is_some() {
                        Some(u64::MAX)
                    } else {
                        resume.session_limit
                    },
                    if binding.is_some() {
                        None
                    } else {
                        resume.request_limit
                    },
                    resume.trace_instances.clone(),
                    local_start_ordinal,
                    resume.t_star,
                    resume.partition,
                    // Controller-owned full passes use the fresh global source above;
                    // only autonomous sources enter the finite local full-pass constructor.
                    full_pass_requested && binding.is_none(),
                )?);
                match binding {
                    Some((lane, phase)) => {
                        lane.resumed_source(source, *phase, !resume.phase.common().is_warmup())
                    }
                    None => source,
                }
            }
        }
    };
    let source: Rc<dyn GraphTraceSource> =
        match (&resume.request_budget, &resume.controller_binding) {
            (Some(budget), None) => Rc::new(WireCappedGraphTraceSource::new(
                source,
                budget.clone(),
                resume
                    .original_plans
                    .iter()
                    .map(|plan| plan.trace.id.clone())
                    .collect(),
            )),
            _ => source,
        };
    assemble_graph_workload(
        resume.clock.clone(),
        source,
        placement,
        resume.arrival.clone(),
        resume.run_failure.clone(),
        resume.recorded_schedule,
        resume.uses_admission,
        resume.session_slots.clone(),
        resume
            .controller_binding
            .as_ref()
            .map(|(lane, _)| lane.completion_reporter()),
    )
}

#[allow(clippy::too_many_arguments)]
fn graph_ramp_controller(
    spec: &PhaseSpec,
    clock: Rc<dyn Clock>,
    intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    session_slots: Option<Rc<SlotPool>>,
    placement: Rc<dyn TracePlacement>,
    rng_root: RngRoot,
    failures: Rc<GraphPhaseFailures>,
) -> Result<Rc<dyn ScheduledPhaseController>> {
    let common = spec.common();
    let target_rate = spec
        .request_arrival()
        .and_then(|(_, target_rate, _)| target_rate);
    let mut drivers = Vec::new();
    if let Some(ramp) = &common.concurrency_ramp {
        push_concurrency_ramp_driver(
            &mut drivers,
            spec,
            ramp,
            &clock,
            &session_slots,
            rng_root,
            "concurrency_ramp requires graph session admission",
        )?;
    }
    if let Some(ramp) = &common.prefill_ramp {
        let target = common
            .prefill_concurrency
            .ok_or_else(|| anyhow!("prefill_ramp requires prefill_concurrency"))?;
        let strategy = ramp_strategy(ramp, 1.0, target as f64, false, rng_root)?;
        let placement = placement.clone();
        let failures = failures.clone();
        drivers.push(RampDriver::new(clock.clone(), strategy, move |value| {
            if let Err(error) = placement.set_prefill_limit(value.round() as usize) {
                failures.record(format!("applying graph prefill ramp: {error}"));
            }
        }));
    }
    if let Some(ramp) = &common.rate_ramp {
        push_rate_ramp_driver(
            &mut drivers,
            ramp,
            clock.clone(),
            intervals.clone(),
            target_rate,
            rng_root,
        )?;
    }
    crate::phase_decision::ramp::compose_rate_controllers(spec, clock, intervals, drivers)
}

fn graph_adaptive_config(
    phase: &PhaseSpec,
    benchmark_id: &str,
    artifact_dir: &Path,
    run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
) -> Result<Option<AdaptiveRunConfig>> {
    let Some(mut config) = adaptive_run_config(phase, benchmark_id, artifact_dir, None, None)?
    else {
        return Ok(None);
    };
    // The sampler and adaptive assessment use raw Clock coordinates, even
    // when captured transport records use a run-relative origin.
    if let Some(anchor) = run_utc_anchor {
        config.correlation.runtime_origin_ns = Some(anchor.monotonic_ns);
        config.correlation.wall_clock_origin_ns = Some(anchor.utc_ns);
    }
    match config.control_variable {
        AdaptiveControlVariable::Concurrency => {
            ensure!(
                phase.common().concurrency_ramp.is_none(),
                "adaptive graph concurrency cannot be combined with concurrency_ramp"
            );
        }
        AdaptiveControlVariable::PrefillConcurrency => {
            ensure!(
                phase.common().prefill_ramp.is_none(),
                "adaptive graph prefill_concurrency cannot be combined with prefill_ramp"
            );
            let session_target = phase.concurrency().ok_or_else(|| {
                anyhow!("adaptive graph prefill_concurrency requires a session concurrency cap")
            })?;
            ensure!(
                config.maximum <= session_target as f64,
                "adaptive graph prefill_concurrency maximum must be <= concurrency"
            );
        }
        AdaptiveControlVariable::RequestRate => {
            ensure!(
                phase.request_arrival().is_some(),
                "adaptive graph request_rate requires a rate-controlled phase"
            );
            ensure!(
                phase.common().rate_ramp.is_none() && phase.common().rate_series.is_none(),
                "adaptive graph request_rate cannot be combined with rate_ramp or rate_series"
            );
        }
        AdaptiveControlVariable::Users => {
            bail!("adaptive users is not defined for graph phases")
        }
    }
    Ok(Some(config))
}

mod loop_driver;
use loop_driver::LoopDriver;

pub mod phase_ownership;
pub use phase_ownership::GraphPhaseRunFailure;
use phase_ownership::{
    CapturedGraphRecord, GraphMeasuredTraceCells, GraphPhaseExecutionFactory,
    GraphWorkloadCompletion, PreparedGraphPhase,
};

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
use crate::graph::partial_inputs;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod containment_tests {
    use super::*;
    use crate::graph::errors::ToolEnvironmentStage;

    struct NoopProgressSink;

    impl GraphPhaseProgressSink for NoopProgressSink {
        fn record_graph_node_sent(&self, _sent: PhaseSend) -> Result<(), String> {
            Ok(())
        }
        fn record_session_terminal(&self, _cancelled: bool) {}
        fn begin_branch_work(&self) {}
        fn finish_branch_work(&self) -> Result<(), String> {
            Ok(())
        }
        fn record_first_token(&self) {}
        fn record_returned(&self, _returned: PhaseReturn) {}
        fn mark_all_sent(&self) {}
    }

    fn observer_with_failures() -> (GraphPhaseWorkloadObserver, Rc<GraphPhaseFailures>) {
        let failures = Rc::new(GraphPhaseFailures::default());
        let observer = GraphPhaseWorkloadObserver {
            progress: Rc::new(GraphPhaseProgress::new(
                Rc::new(NoopProgressSink),
                failures.clone(),
                Rc::new(RefCell::new(GraphWorkloadReport::default())),
                Rc::new(GraphMeasuredTraceCells::default()),
                Rc::new(GraphLaneLedger::default()),
                false,
                Rc::new(RefCell::new(Vec::new())),
                DagChildTruncationLedger::default(),
                Rc::new(RefCell::new(None)),
            )),
            failures: failures.clone(),
        };
        (observer, failures)
    }

    fn progress_with_measured(
        is_warmup: bool,
    ) -> (
        GraphPhaseProgress,
        Rc<GraphMeasuredTraceCells>,
        Rc<GraphPhaseFailures>,
    ) {
        let failures = Rc::new(GraphPhaseFailures::default());
        let measured = Rc::new(GraphMeasuredTraceCells::default());
        let progress = GraphPhaseProgress::new(
            Rc::new(NoopProgressSink),
            failures.clone(),
            Rc::new(RefCell::new(GraphWorkloadReport::default())),
            measured.clone(),
            Rc::new(GraphLaneLedger::default()),
            is_warmup,
            Rc::new(RefCell::new(Vec::new())),
            DagChildTruncationLedger::default(),
            Rc::new(RefCell::new(None)),
        );
        (progress, measured, failures)
    }

    #[test]
    fn zero_completed_measured_traces_with_attempt_local_failures_fail_visibly() {
        let error = ensure_measured_progress(GraphMeasuredTraceTotals {
            completed: 0,
            trial_local_failed: 2,
        })
        .expect_err("a run whose every measured trace failed attempt-locally must fail");
        assert!(
            error.to_string().contains("graph run measured nothing"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn partial_containment_and_clean_runs_pass_the_containment_boundary() {
        // Partial containment keeps the honest-denominator contract; a run
        // with no trial-local failures (clean, or cancelled before any
        // completion) is untouched by the guard.
        for totals in [
            GraphMeasuredTraceTotals {
                completed: 1,
                trial_local_failed: 2,
            },
            GraphMeasuredTraceTotals {
                completed: 0,
                trial_local_failed: 0,
            },
            GraphMeasuredTraceTotals {
                completed: 3,
                trial_local_failed: 0,
            },
        ] {
            ensure_measured_progress(totals)
                .expect("partial containment and clean runs pass the boundary");
        }
    }

    #[test]
    fn terminal_results_fold_into_the_measured_trace_totals() {
        let (progress, measured, failures) = progress_with_measured(false);
        for trace_id in ["completed", "failed", "cancelled"] {
            progress.admit(&TraceAdmissionInfo {
                trace_id: trace_id.into(),
                node_count: 1,
                arrival_ns: 0,
            });
        }
        progress.complete("completed", 1, false, &Ok(TraceCompletion::Exhausted));
        progress.complete(
            "failed",
            1,
            false,
            &Err(TraceError::ToolEnvironment {
                stage: ToolEnvironmentStage::Start,
                message: "container create refused".into(),
            }),
        );
        progress.complete(
            "cancelled",
            1,
            false,
            &Err(TraceError::Cancelled("stop".into())),
        );

        let totals = measured.snapshot();
        assert_eq!(totals.completed, 1);
        assert_eq!(totals.trial_local_failed, 1);
        // Cancelled terminals never count toward the boundary, and neither
        // trial-local nor cancelled results touch the run-fatal latch.
        assert!(failures.first().is_none());
    }

    #[test]
    fn warmup_traces_never_count_toward_the_containment_boundary() {
        let (progress, measured, _failures) = progress_with_measured(true);
        progress.admit(&TraceAdmissionInfo {
            trace_id: "warmup".into(),
            node_count: 1,
            arrival_ns: 0,
        });
        progress.complete("warmup", 1, false, &Ok(TraceCompletion::Exhausted));
        progress.complete(
            "warmup-failed",
            1,
            false,
            &Err(TraceError::ToolEnvironment {
                stage: ToolEnvironmentStage::Exec,
                message: "warmup exec failed".into(),
            }),
        );

        // Timing-only warmup traces produce no measurements, so neither their
        // completions nor their failures move the containment boundary.
        let totals = measured.snapshot();
        assert_eq!(totals.completed, 0);
        assert_eq!(totals.trial_local_failed, 0);
    }

    #[test]
    fn attempt_local_failures_skip_the_run_fatal_latch() {
        let (observer, failures) = observer_with_failures();

        observer.on_trace_complete(&GraphTraceRunResult {
            trace_id: "attempt-local".into(),
            result: Err(TraceError::ToolEnvironment {
                stage: ToolEnvironmentStage::Start,
                message: "container create refused".into(),
            }),
        });
        assert!(
            failures.first().is_none(),
            "attempt-local failures must never trip the run-fatal latch"
        );

        observer.on_trace_complete(&GraphTraceRunResult {
            trace_id: "integrity".into(),
            result: Err(TraceError::Other("audit join failed".into())),
        });
        assert!(
            failures.first().is_some(),
            "integrity failures still latch the phase"
        );
    }

    #[test]
    fn measured_totals_count_only_non_warmup_terminal_results() {
        let measured = Rc::new(GraphMeasuredTraceCells::default());
        let measured_progress = |is_warmup: bool| {
            GraphPhaseProgress::new(
                Rc::new(NoopProgressSink),
                Rc::new(GraphPhaseFailures::default()),
                Rc::new(RefCell::new(GraphWorkloadReport::default())),
                measured.clone(),
                Rc::new(GraphLaneLedger::default()),
                is_warmup,
                Rc::new(RefCell::new(Vec::new())),
                DagChildTruncationLedger::default(),
                Rc::new(RefCell::new(None)),
            )
        };
        let profiling = measured_progress(false);
        for (trace_id, result) in [
            ("completed", Ok(TraceCompletion::Exhausted)),
            (
                "contained",
                Err(TraceError::ToolEnvironment {
                    stage: ToolEnvironmentStage::Start,
                    message: "container create refused".into(),
                }),
            ),
            (
                "cancelled",
                Err(TraceError::Cancelled("phase grace expired".into())),
            ),
            (
                "unexpected",
                Err(TraceError::Other("audit join failed".into())),
            ),
        ] {
            profiling.admit(&TraceAdmissionInfo {
                trace_id: trace_id.into(),
                node_count: 1,
                arrival_ns: 0,
            });
            progress_complete_terminal(&profiling, trace_id, &result);
        }
        // Warmup traces produce no measurements and never move the totals.
        let warmup = measured_progress(true);
        for (trace_id, result) in [
            ("warmup-completed", Ok(TraceCompletion::Exhausted)),
            (
                "warmup-contained",
                Err(TraceError::ToolEnvironment {
                    stage: ToolEnvironmentStage::Exec,
                    message: "sandbox exec failed".into(),
                }),
            ),
        ] {
            warmup.admit(&TraceAdmissionInfo {
                trace_id: trace_id.into(),
                node_count: 1,
                arrival_ns: 0,
            });
            progress_complete_terminal(&warmup, trace_id, &result);
        }

        assert_eq!(
            measured.snapshot(),
            GraphMeasuredTraceTotals {
                completed: 1,
                trial_local_failed: 1,
            },
            "only non-warmup completions and attempt-local failures count"
        );
    }

    /// Drive one admitted trace to its terminal result.
    fn progress_complete_terminal(
        progress: &GraphPhaseProgress,
        trace_id: &str,
        result: &Result<TraceCompletion, TraceError>,
    ) {
        progress.complete(trace_id, 1, false, result);
    }

    #[test]
    fn ensure_measured_progress_fails_only_on_total_containment() {
        // Partial containment is the recorded contract: completions pass.
        ensure_measured_progress(GraphMeasuredTraceTotals {
            completed: 1,
            trial_local_failed: 3,
        })
        .expect("partial containment passes with honest denominators");
        // No trial-local failures: clean, cancelled, and already
        // run-fatal runs are untouched by the guard.
        ensure_measured_progress(GraphMeasuredTraceTotals {
            completed: 0,
            trial_local_failed: 0,
        })
        .expect("runs without attempt-local failures keep their semantics");
        // Total containment: zero measured completions with trial-local
        // failures measured nothing and must fail visibly.
        let error = ensure_measured_progress(GraphMeasuredTraceTotals {
            completed: 0,
            trial_local_failed: 2,
        })
        .expect_err("zero measured completions with contained failures fails the run");
        assert!(
            error.to_string().contains("measured nothing"),
            "the failure names the containment boundary: {error}"
        );
    }
}
