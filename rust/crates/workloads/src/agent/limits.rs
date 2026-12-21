// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure agent limit evaluation shared by native and embedding drivers.
//! The caller supplies measured time and accounting; no clock is read here.

use crate::agent::action::AgentAction;
use aiperf_core::model::agent::limits::{
    AgentCounters, AgentLimitKind, AgentLimits, AgentTimeLedger,
};

/// Return the first exhausted limit, preserving native precedence exactly.
/// Action-specific counters are checked only before that kind of work starts.
pub fn check_agent_limits(
    bounds: &AgentLimits,
    counters: &AgentCounters,
    times: &AgentTimeLedger,
    history_content_bytes: u64,
    inherited_deadline_exhausted: bool,
    action: &AgentAction,
) -> Option<AgentLimitKind> {
    if inherited_deadline_exhausted {
        return Some(AgentLimitKind::WallTime);
    }
    let limits = [
        (
            bounds.wall_time_ns.map(|n| n.get()),
            times.wall_time_ns,
            AgentLimitKind::WallTime,
        ),
        (
            bounds.working_time_ns.map(|n| n.get()),
            times.working_time_ns(),
            AgentLimitKind::WorkingTime,
        ),
        (
            bounds.tokens.uncached_input,
            counters.uncached_input_tokens,
            AgentLimitKind::UncachedInputTokens,
        ),
        (
            bounds.tokens.cached_input,
            counters.cached_input_tokens,
            AgentLimitKind::CachedInputTokens,
        ),
        (
            bounds.tokens.output,
            counters.output_tokens,
            AgentLimitKind::OutputTokens,
        ),
        (
            bounds.tokens.total,
            counters.total_tokens(),
            AgentLimitKind::TotalTokens,
        ),
    ];
    for (cap, used, kind) in limits {
        if cap.is_some_and(|cap| used >= cap) {
            return Some(kind);
        }
    }
    match action {
        AgentAction::CallModel(_) if counters.model_calls >= bounds.model_calls.get() => {
            Some(AgentLimitKind::ModelCalls)
        }
        AgentAction::CallModel(_)
            if bounds
                .history_bytes
                .is_some_and(|cap| history_content_bytes >= u64::from(cap.get())) =>
        {
            Some(AgentLimitKind::HistoryBytes)
        }
        AgentAction::RunTools(_) | AgentAction::Delegate(_)
            if bounds
                .tool_calls
                .is_some_and(|cap| counters.tool_calls >= cap.get()) =>
        {
            Some(AgentLimitKind::ToolCalls)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{
        action::{ModelCall, ToolBatch},
        presets,
    };
    use aiperf_core::model::agent::{
        spec::AgentPresetId, stop::AgentStopReason, trajectory::ModelCallIndex,
    };

    #[test]
    fn limit_precedence_and_action_specific_charges_match_native_driver() {
        let spec = presets::resolve(AgentPresetId::Echo, 2, "task", false).unwrap();
        let mut bounds = spec.limits.clone();
        bounds.tool_calls = std::num::NonZeroU32::new(3);
        let counters = AgentCounters {
            model_calls: 2,
            tool_calls: 3,
            ..Default::default()
        };
        let time = AgentTimeLedger::default();
        let model = AgentAction::CallModel(ModelCall {
            call: ModelCallIndex::new(2),
            max_output_tokens: None,
        });
        assert_eq!(
            check_agent_limits(&bounds, &counters, &time, 0, false, &model),
            Some(AgentLimitKind::ModelCalls)
        );
        assert_eq!(
            check_agent_limits(&bounds, &counters, &time, 0, true, &model),
            Some(AgentLimitKind::WallTime)
        );
        let tools = AgentAction::RunTools(ToolBatch { calls: Vec::new() });
        assert_eq!(
            check_agent_limits(&bounds, &counters, &time, 0, false, &tools),
            Some(AgentLimitKind::ToolCalls)
        );
        assert_eq!(
            check_agent_limits(
                &bounds,
                &counters,
                &time,
                0,
                false,
                &AgentAction::Finish(AgentStopReason::Submitted)
            ),
            None
        );
    }

    #[test]
    fn history_ceiling_uses_charged_content_not_json_envelope_bytes() {
        let spec = presets::resolve(AgentPresetId::Echo, 2, "task", false).unwrap();
        let mut bounds = spec.limits.clone();
        bounds.history_bytes = std::num::NonZeroU32::new(10);
        let model = AgentAction::CallModel(ModelCall {
            call: ModelCallIndex::new(0),
            max_output_tokens: None,
        });
        assert_eq!(
            check_agent_limits(
                &bounds,
                &AgentCounters::default(),
                &AgentTimeLedger::default(),
                9,
                false,
                &model
            ),
            None
        );
        assert_eq!(
            check_agent_limits(
                &bounds,
                &AgentCounters::default(),
                &AgentTimeLedger::default(),
                10,
                false,
                &model
            ),
            Some(AgentLimitKind::HistoryBytes)
        );
    }
}
