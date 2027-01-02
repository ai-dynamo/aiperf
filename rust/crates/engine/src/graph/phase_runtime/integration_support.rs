// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native selected-output construction and result probes.

use std::rc::Rc;

use aiperf_workloads::graph::execution::TracePlacement;
use aiperf_workloads::graph::placement::PreparedGraphAllocation;

use crate::graph::execution::SelectedShardHandoff;

/// Complete native backend inputs, including the selected handoff channel.
pub struct PreparedBackendInputs {
    /// Actual prepared allocation.
    pub allocation: PreparedGraphAllocation,
    /// Original phase placement.
    pub placement: Rc<dyn TracePlacement>,
    /// Whether node records are required by this backend.
    pub requires_node_records: bool,
    /// Caller-authored optional selected-output handoffs.
    pub selected_shards: Option<std::sync::mpsc::Receiver<SelectedShardHandoff>>,
}

impl PreparedBackendInputs {
    /// Transfer every native backend fact without defaults or fixture selection.
    pub fn into_prepared_backend(self) -> super::PreparedGraphPhaseBackend {
        super::PreparedGraphPhaseBackend {
            allocation: self.allocation,
            placement: self.placement,
            requires_node_records: self.requires_node_records,
            selected_shards: self.selected_shards,
        }
    }
}

impl super::GraphPhaseRunOutput {
    /// Transfer actual selected-output handoffs without cloning their authority.
    pub fn take_selected_outputs_for_probe(
        &mut self,
    ) -> Vec<crate::kernel::output_worker::DrainedOutput> {
        std::mem::take(&mut self.selected_outputs)
    }

    /// Read the number of selected-output handoffs still owned by the result.
    pub fn selected_output_count_for_probe(&self) -> usize {
        self.selected_outputs.len()
    }
}
