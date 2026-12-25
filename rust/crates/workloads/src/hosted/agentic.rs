// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-scoped logical inputs shared by every hosted AgentX phase.

use std::{rc::Rc, sync::Arc};

use crate::phase_decision::agentic_replay::WarmupHandoffCarrier;
use crate::scheduling::agentic_tree::{AgenticLanePlan, TreeSpec};
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;

/// Static tree facts and one carrier, not a second agentic scheduler.
#[derive(Clone)]
pub struct AgenticInputs<T = Arc<Vec<TreeSpec>>> {
    pub benchmark_id: String,
    pub trees: T,
    pub lanes: Arc<AgenticLanePlan>,
    pub cache_bust_target: CacheBustTarget,
    pub warmup_handoff: WarmupHandoffCarrier,
}

impl AgenticInputs {
    /// Transfer the prepared owner once at start; phases clone only the local
    /// shared handle required by the agentic runtime.
    pub fn into_local(self) -> AgenticInputs<Rc<Vec<TreeSpec>>> {
        AgenticInputs {
            benchmark_id: self.benchmark_id,
            trees: Rc::new(Arc::unwrap_or_clone(self.trees)),
            lanes: self.lanes,
            cache_bust_target: self.cache_bust_target,
            warmup_handoff: self.warmup_handoff,
        }
    }
}

/// Instantiate the existing driver after start, sharing one logical handoff
/// across phases. No source selection, cursor rewrite or timer policy lives here.
pub fn workload(
    spec: &aiperf_core::protocol::protocol_dto::PhaseSpec,
    source: Box<dyn crate::multiturn::ConversationSource>,
    inputs: &AgenticInputs<Rc<Vec<TreeSpec>>>,
) -> Result<Rc<dyn crate::scheduling::scheduled::Workload>, crate::hosted::EmbedError> {
    use crate::phase_decision::agentic_replay::{
        AgenticPhase, AgenticReplayConfig, AgenticReplayWorkload, agentic_max_tokens_override,
        agentic_phase_role,
    };
    let aiperf_core::protocol::protocol_dto::PhaseSpec::AgenticReplay {
        idle_gap_cap_seconds,
        system_idle_gap_cap_seconds,
        burst_phase_starts,
        concurrency,
        ..
    } = spec
    else {
        return Err(lowering("expected an AgenticReplay phase"));
    };
    let common = spec.common();
    if common.concurrency_ramp.is_some()
        || common.prefill_ramp.is_some()
        || common.rate_ramp.is_some()
    {
        return Err(lowering(
            "agentic_replay phases own their dispatch timing and do not accept ramps",
        ));
    }
    let phase = agentic_phase_role(spec);
    let config = AgenticReplayConfig {
        phase,
        system_idle_gap_cap_ms: system_idle_gap_cap_seconds.map(|seconds| seconds * 1000.0),
        burst_phase_starts: *burst_phase_starts,
        benchmark_id: inputs.benchmark_id.clone(),
        cache_bust_target: inputs.cache_bust_target,
        trees: inputs.trees.clone(),
        concurrency: *concurrency,
        lanes: inputs.lanes.clone(),
        cache_warmup_duration_s: if phase == AgenticPhase::Warmup {
            common.agentic_cache_warmup_duration
        } else {
            None
        },
        warmup_requests_per_lane: if phase == AgenticPhase::Warmup {
            common.warmup_requests_per_lane
        } else {
            None
        },
        max_tokens_override: agentic_max_tokens_override(spec),
        warmup_handoff: inputs.warmup_handoff.clone(),
        root_idle_gap_cap_seconds: *idle_gap_cap_seconds,
    };
    Ok(Rc::new(
        AgenticReplayWorkload::new(source, config).map_err(lowering)?,
    ))
}

pub fn lowering(error: impl std::fmt::Display) -> crate::hosted::EmbedError {
    crate::hosted::EmbedError::Lowering(Box::new(std::io::Error::other(error.to_string())))
}
