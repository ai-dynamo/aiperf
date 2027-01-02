// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit construction and transfer of the actual resident endpoint binding.

use super::*;
use crate::multiturn::PreparedTurnEndpointResolver;
use aiperf_core::endpoints::PreparedEndpointTable;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use std::{rc::Rc, sync::Arc};

/// An opaque handle to the coordinator's actual table/default binding.
pub struct ResidentDatasetEndpointBindingProbe(super::ResidentDatasetEndpointBinding);

impl ResidentDatasetEndpointBindingProbe {
    /// Construct the actual binding from the caller's exact table and default.
    pub fn new(table: Arc<PreparedEndpointTable>, default: PreparedEndpointReference) -> Self {
        Self(super::ResidentDatasetEndpointBinding::new(table, default))
    }

    /// Resolve through the actual retained endpoint table.
    pub fn resolver(&self) -> anyhow::Result<Rc<dyn PreparedTurnEndpointResolver>> {
        self.0.resolver()
    }
}

impl super::PreparedDatasetInput {
    /// Transfer the caller's optional actual binding without changing the resident dataset.
    pub fn set_resident_endpoint_binding_for_probe(
        &mut self,
        binding: Option<ResidentDatasetEndpointBindingProbe>,
    ) {
        self.resident_endpoint_binding = binding.map(|binding| binding.0);
    }
}

/// Complete explicit inputs transferred unchanged to the actual PreparedDatasetInput owner.
pub struct PreparedDatasetInputProbeParts {
    /// Canonical endpoint-bound resident dataset used by every scheduled phase.
    pub dataset: Arc<Dataset>,
    /// Exact coordinator endpoint identity used when the resident dataset was
    /// prepared. Absent until scheduled lowering publishes the immutable dataset.
    pub resident_endpoint_binding: Option<ResidentDatasetEndpointBindingProbe>,
    /// Dataset-local seed overriding the run root.
    pub random_seed: Option<u64>,
    /// Fallback requested output length for rows without one.
    pub default_output_tokens: usize,
    /// Whether the detected dataset type omits the Python-compatible inputs artifact.
    pub skip_inputs_json: bool,
    /// Resolved ordinary scheduled marker policy, separate from AgentX reset semantics.
    pub cache_bust_target: Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    /// Resolved static marker placement for agentic replay; absent for other inputs.
    /// Execution must not infer this policy from composed message bytes or identities.
    pub agentic_cache_bust_target:
        Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    /// Side-channel subagent join-gate specs for the `agentic_replay` timing
    /// mode (empty for every non-agentic dataset). Carried alongside the
    /// intentionally DAG-free composed dataset and threaded into
    /// `AgenticReplayConfig` at phase-plan build time.
    pub agentic_trees: std::sync::Arc<Vec<crate::scheduling::agentic_tree::TreeSpec>>,
    /// Concurrency-lane plan for trajectory agentic replay (empty otherwise).
    pub agentic_lanes: std::sync::Arc<crate::scheduling::agentic_tree::AgenticLanePlan>,
    /// Type-erased cross-phase accelerated cache-warmup handoff carrier (Python
    /// warmup→profiling `ConversationState` handoff). Empty for every non-agentic
    /// or non-accelerated dataset; `lower_legacy_agentic` installs a live carrier
    /// only when `--agentic-cache-warmup-duration` is set. Threaded into both
    /// agentic `AgenticReplayConfig` instances at phase-plan build time.
    pub warmup_handoff: crate::scheduling::agentic_tree::WarmupHandoffCarrierAny,
    /// End a multi-turn conversation when a turn is truncated at the
    /// output-token cap.
    pub end_conversation_on_truncation: bool,
}

impl PreparedDatasetInputProbeParts {
    /// Transfer every supplied field without selecting fixture policy or defaults.
    pub fn into_prepared_input(self) -> super::PreparedDatasetInput {
        super::PreparedDatasetInput {
            dataset: self.dataset,
            resident_endpoint_binding: self.resident_endpoint_binding.map(|binding| binding.0),
            detected_input_format: None,
            random_seed: self.random_seed,
            default_output_tokens: self.default_output_tokens,
            skip_inputs_json: self.skip_inputs_json,
            cache_bust_target: self.cache_bust_target,
            cache_bust_media_uuids: false,
            agentic_cache_bust_target: self.agentic_cache_bust_target,
            agentic_trees: self.agentic_trees,
            agentic_lanes: self.agentic_lanes,
            warmup_handoff: self.warmup_handoff,
            end_conversation_on_truncation: self.end_conversation_on_truncation,
            remote_provenance: None,
        }
    }
}
