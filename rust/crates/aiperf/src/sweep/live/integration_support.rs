// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin access to the actual local sweep publisher and its live server.

#![expect(
    clippy::expect_used,
    reason = "test-util fixture: a fault probe that cannot reach a uniquely owned server \
              fails the integration test"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::config::model::phase::SlaFilter;
use aiperf_core::config::model::runtime::Runtime;
use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
use aiperf_core::planner_protocol::Objective;
use aiperf_results::live_view::identity::LiveIdentity;
use aiperf_results::live_view::sweep::{SweepPhase, SweepSpec};
use aiperf_workloads::resolve::planner::AdaptiveCellEarlyStop;

use crate::sweep::trials::ProfileRunResult;

/// Caller-owned plan inputs supplied to the actual publisher.
pub struct PlanDeclaration {
    /// Swept parameter names in declared order.
    pub params: Vec<String>,
    /// Declared trial ordering.
    pub order: Option<String>,
    /// Declared trials per cell.
    pub trials_per_cell: Option<u32>,
}

/// Caller-owned terminal observation supplied to the actual publisher.
pub enum RunEnd<'a> {
    /// Actual finalized successful summary.
    Succeeded(&'a RunSummaryObservation),
    /// Actual failed outcome.
    Failed(String),
    /// Actual cancelled outcome.
    Cancelled,
}

/// Actual publisher, retaining its original wire ledger and live server.
pub struct SweepLivePublisher(super::SweepLivePublisher);

impl SweepLivePublisher {
    /// Start through the actual listener owner, including its disabled early
    /// returns. `run_identity` is the invocation's `benchmark_id` the served
    /// sweep identity derives from.
    pub fn start(runtime: Option<&Runtime>, run_identity: &str) -> anyhow::Result<Option<Self>> {
        super::SweepLivePublisher::start(runtime, run_identity).map(|publisher| publisher.map(Self))
    }

    /// Supply declared plan facts to the actual encoder.
    pub fn declare(
        &mut self,
        model: Option<&str>,
        total_variations: Option<u32>,
        runs_planned: Option<u32>,
        spec: SweepSpec,
        plan: &PlanDeclaration,
    ) {
        self.0.declare(
            model,
            total_variations,
            runs_planned,
            spec,
            &super::PlanDeclaration {
                params: plan.params.clone(),
                order: plan.order.clone(),
                trials_per_cell: plan.trials_per_cell,
            },
        );
    }

    /// Publish the caller's declared cell through the actual encoder.
    pub fn cell(
        &self,
        index: u32,
        label: &str,
        values: BTreeMap<String, String>,
        trials_planned: u32,
    ) {
        self.0.cell(index, label, values, trials_planned);
    }

    /// Publish the actual host admission.
    pub fn run_started(&self, id: &str, cell_index: u32, trial: u32) {
        self.0.run_started(id, cell_index, trial);
    }

    /// Publish the actual host execution transition.
    pub fn trial_executing(&self, id: &str) {
        self.0.trial_executing(id);
    }

    /// Supply the caller's terminal observation to the actual publisher.
    pub fn run_finished(&self, id: &str, end: RunEnd<'_>) {
        self.0.run_finished(
            id,
            match end {
                RunEnd::Succeeded(summary) => crate::sweep::dashboard::RunEnd::Succeeded(summary),
                RunEnd::Failed(error) => crate::sweep::dashboard::RunEnd::Failed(error),
                RunEnd::Cancelled => crate::sweep::dashboard::RunEnd::Cancelled,
            },
        );
    }

    /// Replay a durable cell with its actual early-stop cause.
    pub fn replay_cell(
        &self,
        index: u32,
        label: &str,
        values: BTreeMap<String, String>,
        trials_planned: u32,
        results: &[ProfileRunResult],
        early_stop: Option<AdaptiveCellEarlyStop>,
    ) {
        self.0
            .replay_cell(index, label, values, trials_planned, results, early_stop);
    }

    /// Replay a durable trial through the actual resumed-sweep owner.
    pub fn replay_trial(&self, cell_index: u32, result: &ProfileRunResult) {
        self.0.replay_trial(cell_index, result);
    }

    /// Publish the actual host convergence observation.
    pub fn cell_converged(&self, index: u32) {
        self.0.cell_converged(index);
    }

    /// Supply the caller's cooldown duration to the actual publisher.
    pub fn cooldown(&self, seconds: f64) {
        self.0.cooldown(seconds);
    }

    /// Publish the actual host cooldown end.
    pub fn cooldown_ended(&self) {
        self.0.cooldown_ended();
    }

    /// Supply the caller's planner verdict to the actual publisher.
    pub fn verdict(&self, stop_kind: Option<&str>, iteration_count: Option<u32>) {
        self.0.verdict(stop_kind, iteration_count);
    }

    /// Publish the actual host terminal phase and ledger accounting.
    pub fn finish(&self, phase: SweepPhase) {
        self.0.finish(phase);
    }

    /// Observe the actual bound listener port.
    pub fn port(&self) -> u16 {
        self.0.server.port()
    }

    /// Borrow the actual host-minted sweep identity.
    pub fn id(&self) -> &str {
        &self.0.sweep_id
    }

    /// Read the existing live-server drop counters without reconstructing them.
    pub fn frame_drops(&self) -> crate::live::web::SweepFrameDropCounts {
        self.0.server.sweep_frame_drops()
    }

    /// Observe the real accept loop entering its post-terminal hold.
    pub fn take_hold_started(&mut self) -> std::sync::mpsc::Receiver<i64> {
        self.0.server.take_hold_started()
    }

    /// Disconnect the actual sweep ingest before the next terminal.
    pub fn disconnect_sweep_ingest(&mut self) {
        Arc::get_mut(&mut self.0.server)
            .expect("test publisher uniquely owns its server")
            .disconnect_sweep_ingest_probe();
    }

    /// Replace the actual drain with a panicking thread before the next terminal.
    pub fn panic_sweep_drain(&mut self) {
        Arc::get_mut(&mut self.0.server)
            .expect("test publisher uniquely owns its server")
            .panic_sweep_drain_probe();
    }
}

/// Resolve the actual static sweep declaration.
pub fn static_spec(
    sweep_type: Option<&str>,
    recipe_name: Option<&str>,
    filters: &[SlaFilter],
) -> SweepSpec {
    super::static_spec(sweep_type, recipe_name, filters)
}

/// Resolve the actual adaptive sweep declaration.
pub fn search_spec(objectives: &[Objective], filters: &[SlaFilter]) -> SweepSpec {
    super::search_spec(objectives, filters)
}

/// Classify the actual host terminal observation.
pub fn end_phase(is_cancelled: bool, any_trial_failed: bool) -> SweepPhase {
    super::end_phase(is_cancelled, any_trial_failed)
}

/// Apply the actual per-child server binding decision.
pub fn child_binds_per_run_server(sweep_server: bool) -> bool {
    super::child_binds_per_run_server(sweep_server)
}

/// Construct identity through the actual per-run owner.
pub fn run_identity(benchmark_id: &str) -> LiveIdentity {
    crate::live::web::run_identity(benchmark_id)
}
