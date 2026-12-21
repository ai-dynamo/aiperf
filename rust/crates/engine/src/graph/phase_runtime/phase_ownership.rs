// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native partial graph execution failure with selected-output custody.

use super::GraphPhaseRunOutput;

/// Drained ordinary native execution failure with real records, terminal phase
/// facts, and every selected output reachable before finalization.
#[derive(thiserror::Error)]
#[error("{source}")]
pub struct GraphPhaseRunFailure {
    /// The original ordinary execution failure.
    pub source: anyhow::Error,
    /// Execution phase that failed.
    pub phase_index: usize,
    /// The actual drained partial native result.
    pub partial: Box<GraphPhaseRunOutput>,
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
