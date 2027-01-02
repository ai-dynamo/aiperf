// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live, non-durable suite activity for presentation: trial stages, budgets,
//! model calls, and admission pauses. None of it is journaled, none of it is
//! authority, and a trial's score never depends on whether it was observed.
//! Durable progress stays on [`super::progress::EvalRunProgress`].
//!
//! Callbacks arrive from the scheduler thread and from every worker thread,
//! so implementations are `Send + Sync` and must return promptly without
//! blocking (a bounded, drop-on-backlog queue is the expected shape).

use std::time::Duration;

use aiperf_engine::kernel::agent::model::ModelCallOutcome;

use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::stage::TrialStage;

/// One trial's resolved budgets, reported when its agent session opens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrialBudgetObservation {
    /// The session's model-call ceiling.
    pub model_calls: Option<u32>,
    /// The trial's agent wall budget (provisioning counts against it).
    pub wall_time: Option<Duration>,
}

/// One settled model call of a trial's agent session (root or child).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelCallObservation {
    /// The request reached the endpoint (it has a standard record): a
    /// completion, a provider failure, or a rejected output. Refusals,
    /// cancellations, and projections settled before issue are not issued.
    pub is_issued: bool,
    /// The call completed with a response.
    pub is_completed: bool,
    /// Issue to settlement, when the call completed.
    pub latency: Option<Duration>,
    /// Issue to the first meaningful token, when observed.
    pub time_to_first_token: Option<Duration>,
    /// Server-reported prompt tokens (including cached).
    pub prompt_tokens: u64,
    /// Of those, served from the provider's prompt cache.
    pub cached_prompt_tokens: u64,
    /// Server-reported completion tokens.
    pub completion_tokens: u64,
}

impl ModelCallObservation {
    /// The presentation facts of one settled call.
    #[must_use]
    pub fn of(outcome: &ModelCallOutcome) -> Self {
        match outcome {
            ModelCallOutcome::Completed {
                usage,
                start_ns,
                first_token_ns,
                end_ns,
                ..
            } => {
                let span = |end: i64| {
                    u64::try_from(end.saturating_sub(*start_ns))
                        .ok()
                        .map(Duration::from_nanos)
                };
                Self {
                    is_issued: true,
                    is_completed: true,
                    latency: span(*end_ns),
                    time_to_first_token: first_token_ns.and_then(span),
                    prompt_tokens: u64::from(usage.prompt_tokens),
                    cached_prompt_tokens: u64::from(usage.cached_prompt_tokens),
                    completion_tokens: u64::from(usage.completion_tokens),
                }
            }
            ModelCallOutcome::Failed { .. } | ModelCallOutcome::ModelOutputRejected { .. } => {
                Self {
                    is_issued: true,
                    ..Self::default()
                }
            }
            _ => Self::default(),
        }
    }
}

/// A presentation-only observer of live suite activity. Every method has a
/// no-op default so an observer implements only what it shows.
pub trait EvalRunLive: Send + Sync {
    /// A live trial entered `stage`.
    fn stage(&self, _key: &TrialKey, _stage: TrialStage) {}

    /// A live trial's agent session opened with these budgets.
    fn budget(&self, _key: &TrialKey, _budget: TrialBudgetObservation) {}

    /// A live trial's agent session settled one model call.
    fn model_call(&self, _key: &TrialKey, _call: ModelCallObservation) {}

    /// The admission breaker paused (`true`) or resumed (`false`) new trials.
    fn admission_paused(&self, _is_paused: bool) {}

    /// The trial's trajectory-record span observer, when this surface
    /// observes live session/model/tool spans (the eval observatory's
    /// tap). Default: none — a surface without a span tap attaches nothing
    /// and the capability map stays honest about it.
    fn span_observer(
        &self,
        _key: &TrialKey,
    ) -> Option<aiperf_results::agent::observe::TrajectoryRecordObserver> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::agent::trajectory::Usage;

    #[test]
    fn a_completed_call_reports_latency_ttft_and_usage_and_others_report_none() {
        let completed = ModelCallOutcome::Completed {
            message: aiperf_core::model::exchange::wire::ChatMessage {
                role: aiperf_core::model::exchange::wire::ChatRole::Assistant,
                content: Some("ok".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning: None,
            },
            finish: aiperf_core::model::exchange::measure::FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 120,
                cached_prompt_tokens: 100,
                completion_tokens: 7,
            },
            record_uuid: uuid::Uuid::nil(),
            start_ns: 1_000,
            first_token_ns: Some(3_000),
            end_ns: 11_000,
        };
        let observed = ModelCallObservation::of(&completed);
        assert!(observed.is_issued && observed.is_completed);
        assert_eq!(observed.latency, Some(Duration::from_nanos(10_000)));
        assert_eq!(
            observed.time_to_first_token,
            Some(Duration::from_nanos(2_000))
        );
        assert_eq!(
            (
                observed.prompt_tokens,
                observed.cached_prompt_tokens,
                observed.completion_tokens
            ),
            (120, 100, 7)
        );
        assert_eq!(
            ModelCallObservation::of(&ModelCallOutcome::ContextOverflow),
            ModelCallObservation::default()
        );
    }
}
