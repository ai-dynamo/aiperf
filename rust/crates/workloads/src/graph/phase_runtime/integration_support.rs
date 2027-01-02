// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit access to actual graph phase output and execution ownership.

use crate::graph::execution::TracePlacement;
use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::rng::RngRoot;
use std::{path::Path, rc::Rc};

use crate::graph::events::GraphReportSessionSequence;
pub use {
    crate::graph::phase_runtime::phase_ownership::CapturedGraphRecord,
    crate::graph::phase_runtime::phase_ownership::GraphMeasuredTraceCells,
    crate::graph::phase_runtime::phase_ownership::GraphPhaseExecutionFactory,
    crate::graph::phase_runtime::phase_ownership::GraphPhaseRunFailure,
    crate::graph::phase_runtime::phase_ownership::GraphWorkloadCompletion,
    crate::graph::phase_runtime::phase_ownership::PreparedGraphPhase,
};

/// Every original argument to native graph phase preparation.
pub struct PrepareGraphPhaseInputs<'a> {
    /// Execution phase index.
    pub phase_index: usize,
    /// Original optional profiling index.
    pub profiling_index: Option<usize>,
    /// Complete authored phase.
    pub phase: &'a PhaseSpec,
    /// The run's complete authored phase list, `phase` included. The phase's
    /// recorded schedule is derived from it exactly as the phase runtime does
    /// (`phase_recorded_schedule`): a `weka_trace`/`tracelab` profiling phase
    /// replays recorded floors whenever any profiling phase of the run is a
    /// fixed schedule, so the phase alone cannot decide it.
    pub run_phases: &'a [PhaseSpec],
    /// Run benchmark identity.
    pub benchmark_id: &'a str,
    /// Original artifact root.
    pub artifact_dir: &'a Path,
    /// Actual graph input.
    pub input: &'a GraphInputBundle,
    /// Original clock, without changing its classification.
    pub clock: Rc<dyn Clock>,
    /// Original seeded identity root.
    pub rng_root: RngRoot,
    /// Authored trajectory window.
    pub t_star: crate::graph::tstar::TStarWindow,
    /// Actual trace instance sequence.
    pub trace_instances: crate::graph::workload::GraphTraceInstanceSequence,
    /// Actual report session sequence supplied by the caller.
    pub report_sessions: GraphReportSessionSequence,
    /// Caller-authored optional session admission.
    pub session_slots: Option<Rc<crate::adaptive::SlotPool>>,
    /// The original backend factory, never replaced by this owner.
    pub backends: &'a dyn super::GraphPhaseBackendFactory,
    /// Authored failure policy.
    pub on_failure: OnFailure,
    /// Original optional DAG child stop policy.
    pub dag_child_stop: Option<crate::graph::policy::DagChildStopConfig>,
    /// Actual optional controller lane.
    pub controller_lane: Option<&'a crate::graph::credit_work::ControllerGraphLane>,
    /// Whether the run authored any warmup phase.
    pub has_warmup_phase: bool,
}

/// Invoke the actual phase preparer with every supplied input unchanged.
pub fn prepare_graph_phase(
    inputs: PrepareGraphPhaseInputs<'_>,
) -> anyhow::Result<PreparedGraphPhase> {
    super::prepare_graph_phase(
        inputs.phase_index,
        inputs.profiling_index,
        inputs.phase,
        super::phase_recorded_schedule(
            &inputs.input.metadata.format,
            inputs.run_phases,
            inputs.phase,
        ),
        inputs.benchmark_id,
        inputs.artifact_dir,
        inputs.input,
        inputs.clock,
        None,
        inputs.rng_root,
        inputs.t_star,
        inputs.trace_instances,
        inputs.report_sessions,
        inputs.session_slots,
        inputs.backends,
        inputs.on_failure,
        inputs.dag_child_stop,
        inputs.controller_lane,
        inputs.has_warmup_phase,
        // This helper models an unpartitioned preparation. `PrepareGraphPhaseInputs`
        // carries no partition authority, so no caller can supply one; passing
        // `None` states that rather than inventing a value, and models an
        // unpartitioned preparation.
        None,
        // The helper prepares one phase in isolation, so it carries no loop
        // warmup driver across a boundary.
        &mut None,
    )
}

/// Resolve the actual phase configuration with the caller's explicit seamless policy.
pub fn phase_config(
    phase: &PhaseSpec,
    seamless_to_next: bool,
) -> anyhow::Result<crate::timing::PhaseConfig> {
    crate::scheduled_phase::policy::phase_config(phase, seamless_to_next)
}

impl PreparedGraphPhase {
    /// Clone the exact observed placement retained by the prepared phase.
    pub fn placement_for_probe(&self) -> Rc<dyn TracePlacement> {
        self.placement.clone()
    }
}

impl GraphWorkloadCompletion {
    /// Read whether the actual workload started.
    pub fn started_for_probe(&self) -> bool {
        self.started.get()
    }
    /// Read whether the actual workload terminal drain completed.
    pub fn drained_for_probe(&self) -> bool {
        self.drained.get()
    }
    /// Read whether the actual execution failed.
    pub fn execution_failed_for_probe(&self) -> bool {
        self.execution_failed.get()
    }
    /// Read whether force completion was used.
    pub fn forced_for_probe(&self) -> bool {
        self.forced.get()
    }
}
