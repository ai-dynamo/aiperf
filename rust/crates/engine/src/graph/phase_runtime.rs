// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native graph phase execution and selected-output finalization.
//!
//! Backend-neutral phase orchestration lives in `aiperf-workloads`. This module
//! owns only the native selected-shard intake, complete/partial result shape,
//! and the final output-worker reconciliation around that shared driver.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::report::report_output::BranchStats;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::graph::credit_work::ControllerGraphLane;
use aiperf_workloads::graph::execution::TracePlacement;
use aiperf_workloads::graph::phase_runtime::{
    GraphMeasuredTraceTotals, GraphPartitionAuthority, GraphPhaseBackendConfig,
    GraphPhaseRunFailure as NeutralGraphPhaseRunFailure,
    GraphPhaseRunOutput as NeutralGraphPhaseRunOutput,
};
use aiperf_workloads::graph::placement::PreparedGraphAllocation;
use aiperf_workloads::graph::supplement::GraphPhaseSupplement;
use aiperf_workloads::graph::tstar::TStarWindow;
use aiperf_workloads::graph::workload::GraphWorkloadReport;
use aiperf_workloads::input::graph_input::LazyGraphTraceSourceFactory;
use aiperf_workloads::scheduling::memory_inventory::MemoryInventoryPublication;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_workloads::timing::{PhaseObserver, PhaseStats};
use anyhow::Result;
use uuid::Uuid;

use crate::graph::execution::SelectedShardHandoff;
use crate::kernel::output_worker::DrainedOutput;

pub mod phase_ownership;
pub mod selected_outputs;

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

/// One native phase backend, including its selected-output terminal handoff.
pub struct PreparedGraphPhaseBackend {
    /// Actual successfully prepared placement width.
    pub allocation: PreparedGraphAllocation,
    pub placement: Rc<dyn TracePlacement>,
    pub requires_node_records: bool,
    /// Receives each admitted worker's terminal selected-output handoff when
    /// the placement tears down. The native finalizer owns its census and drain.
    pub selected_shards: Option<std::sync::mpsc::Receiver<SelectedShardHandoff>>,
}

impl PreparedGraphPhaseBackend {
    /// Construct a native backend without selected-output capture.
    pub fn new(
        allocation: PreparedGraphAllocation,
        placement: Rc<dyn TracePlacement>,
        requires_node_records: bool,
    ) -> Self {
        Self {
            allocation,
            placement,
            requires_node_records,
            selected_shards: None,
        }
    }
}

/// Native backend construction seam beneath the shared neutral driver.
pub trait GraphPhaseBackendFactory {
    fn prepare_backend(&self, config: GraphPhaseBackendConfig)
    -> Result<PreparedGraphPhaseBackend>;

    fn partition_authority(&self) -> GraphPartitionAuthority {
        GraphPartitionAuthority::NativeEnvironment
    }

    fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>> {
        None
    }

    fn loop_plan(&self) -> Option<Arc<aiperf_workloads::graph::loop_plan::GraphLoopPlan>> {
        None
    }

    fn authored_phase_indices(&self) -> &[Option<usize>] {
        &[]
    }
}

/// Complete native graph result with drained selected outputs attached.
pub struct GraphPhaseRunOutput {
    pub allocation: PreparedGraphAllocation,
    pub captured: Vec<CapturedRecord>,
    pub record_trace_ids: BTreeMap<Uuid, String>,
    pub phases: Vec<PhaseStats>,
    pub workload: GraphWorkloadReport,
    pub measured: GraphMeasuredTraceTotals,
    pub branch_stats: Option<BranchStats>,
    pub supplement: GraphPhaseSupplement,
    /// Actual output receipts and guarded capabilities, one per admitted worker
    /// per phase, reconciled only after every placement has dropped.
    pub selected_outputs: Vec<DrainedOutput>,
}

impl From<NeutralGraphPhaseRunOutput> for GraphPhaseRunOutput {
    fn from(output: NeutralGraphPhaseRunOutput) -> Self {
        Self {
            allocation: output.allocation,
            captured: output.captured,
            record_trace_ids: output.record_trace_ids,
            phases: output.phases,
            workload: output.workload,
            measured: output.measured,
            branch_stats: output.branch_stats,
            supplement: output.supplement,
            selected_outputs: Vec::new(),
        }
    }
}

type SelectedShardIntake = Vec<(usize, std::sync::mpsc::Receiver<SelectedShardHandoff>)>;

/// Adapts native preparation to the neutral factory while taking receiver
/// custody immediately after every successful native preparation.
struct NativeGraphPhaseBackendAdapter<'a> {
    backends: &'a dyn GraphPhaseBackendFactory,
    selected_shards: Rc<RefCell<SelectedShardIntake>>,
}

impl aiperf_workloads::graph::phase_runtime::GraphPhaseBackendFactory
    for NativeGraphPhaseBackendAdapter<'_>
{
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<aiperf_workloads::graph::phase_runtime::PreparedGraphPhaseBackend> {
        let mut prepared = self.backends.prepare_backend(config)?;
        let width = prepared.allocation.width() as usize;
        if let Some(receiver) = prepared.selected_shards.take() {
            self.selected_shards.borrow_mut().push((width, receiver));
        }
        Ok(
            aiperf_workloads::graph::phase_runtime::PreparedGraphPhaseBackend::new(
                prepared.allocation,
                prepared.placement,
                prepared.requires_node_records,
            ),
        )
    }

    fn partition_authority(&self) -> GraphPartitionAuthority {
        self.backends.partition_authority()
    }

    fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>> {
        self.backends.lazy_trace_source()
    }

    fn loop_plan(&self) -> Option<Arc<aiperf_workloads::graph::loop_plan::GraphLoopPlan>> {
        self.backends.loop_plan()
    }

    fn authored_phase_indices(&self) -> &[Option<usize>] {
        self.backends.authored_phase_indices()
    }
}

/// Execute through workloads' neutral driver, then reconcile every selected
/// shard and attach outputs to either the complete or typed partial result.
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
    terminal_callback: Option<aiperf_workloads::graph::phase_runtime::GraphTraceTerminalCallback>,
    record_callback: Option<aiperf_workloads::graph::phase_runtime::GraphRecordCallback>,
    phase_observer: Rc<dyn PhaseObserver>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    controller_lane: Option<ControllerGraphLane>,
    memory: Option<MemoryInventoryPublication>,
) -> Result<GraphPhaseRunOutput> {
    let selected_shards = Rc::new(RefCell::new(Vec::new()));
    let adapter = NativeGraphPhaseBackendAdapter {
        backends,
        selected_shards: selected_shards.clone(),
    };
    let execution = aiperf_workloads::graph::phase_runtime::run_graph_phases(
        phases,
        benchmark_id,
        artifact_dir,
        input,
        clock,
        run_utc_anchor,
        rng_root,
        allow_dataset_wrap,
        cache_bust_enabled,
        t_star,
        phase_sidecars,
        &adapter,
        on_failure,
        terminal_callback,
        record_callback,
        phase_observer,
        cancellation,
        controller_lane,
        memory,
    )
    .await;
    let intake = selected_shards.borrow_mut().drain(..).collect();
    selected_outputs::finish_selected_graph_result(execution, intake).await
}

/// Convert neutral execution results without erasing the typed partial failure.
fn into_native_execution(
    execution: Result<NeutralGraphPhaseRunOutput>,
) -> Result<GraphPhaseRunOutput> {
    match execution {
        Ok(output) => Ok(output.into()),
        Err(error) => match error.downcast::<NeutralGraphPhaseRunFailure>() {
            Ok(failure) => Err(anyhow::Error::new(phase_ownership::GraphPhaseRunFailure {
                source: failure.source,
                phase_index: failure.phase_index,
                partial: Box::new((*failure.partial).into()),
            })),
            Err(error) => Err(error),
        },
    }
}
