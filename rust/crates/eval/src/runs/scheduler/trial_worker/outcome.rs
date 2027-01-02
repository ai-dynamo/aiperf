// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive native outcome projection from the original live settlement.
//!
//! This module never constructs a sealed completion or grading authority and is
//! not called by a stored-document reader. Classification and reward stay owned
//! by the original shared lifecycle and sealed-report composition.

use crate::model::core::outcome::{
    TrialComparability, TrialExecutionState, TrialFidelity, TrialIntegrity, TrialScoreState,
};
use crate::model::report::classification::TrialClassification;
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::stage::TrialStage;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::trajectory::AgentOutcome;

/// Descriptive axes only; original route, outcome and sealed grading stay with the caller.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct NativeOutcomeAxes {
    pub(super) integrity: TrialIntegrity,
    pub(super) execution: TrialExecutionState,
    pub(super) score: TrialScoreState,
    pub(super) comparability: TrialComparability,
    pub(super) fidelity: TrialFidelity,
}

impl NativeOutcomeAxes {
    pub(super) fn from_settlement(
        agent: &AgentOutcome,
        verification: &VerifyRecord,
        classification: TrialClassification,
        reward: Option<f64>,
        has_report: bool,
        fidelity: TrialFidelity,
    ) -> Self {
        let execution = match agent.stop {
            AgentStopReason::Submitted => TrialExecutionState::Completed,
            AgentStopReason::Limit { .. } | AgentStopReason::ContextOverflow => {
                TrialExecutionState::Truncated
            }
            AgentStopReason::Cancelled { .. } => TrialExecutionState::Cancelled,
            AgentStopReason::FormatErrors { .. }
            | AgentStopReason::ProviderFailed { .. }
            | AgentStopReason::SandboxLost
            | AgentStopReason::HarnessFault { .. } => TrialExecutionState::Failed,
        };
        let is_reward_bearing = matches!(
            verification,
            VerifyRecord::Verified { .. }
                | VerifyRecord::PatchApplyFailed {}
                | VerifyRecord::PatchTooLarge { .. }
        );
        let has_selected_score = matches!(classification, TrialClassification::Scored { .. })
            && has_report
            && is_reward_bearing
            && reward.is_some_and(f64::is_finite);
        let mut integrity = match agent.stop {
            AgentStopReason::ProviderFailed { class } => provider_integrity(class),
            AgentStopReason::SandboxLost | AgentStopReason::HarnessFault { .. } => {
                TrialIntegrity::InvalidRuntime
            }
            AgentStopReason::Submitted
            | AgentStopReason::Limit { .. }
            | AgentStopReason::ContextOverflow
            | AgentStopReason::FormatErrors { .. }
            | AgentStopReason::Cancelled { .. } => TrialIntegrity::Valid,
        };
        if integrity == TrialIntegrity::Valid
            && let Some(child) = agent.child_fault
        {
            integrity = match child {
                ChildFault::ProviderFailed {
                    class: ProviderFailureClass::Refused,
                } => TrialIntegrity::InvalidEvidence,
                ChildFault::ProviderFailed { class } => provider_integrity(class),
                ChildFault::HarnessFault { .. } => TrialIntegrity::InvalidRuntime,
            };
        }
        if integrity == TrialIntegrity::Valid {
            integrity = if fidelity != TrialFidelity::NativeControlled
                || (is_reward_bearing && !has_report)
            {
                TrialIntegrity::InvalidEvidence
            } else if matches!(
                classification,
                TrialClassification::InfrastructureFailed { .. }
                    | TrialClassification::HarnessFault { .. }
            ) {
                TrialIntegrity::InvalidRuntime
            } else {
                match verification {
                    VerifyRecord::Verified { .. }
                    | VerifyRecord::PatchApplyFailed {}
                    | VerifyRecord::PatchTooLarge { .. }
                        if !has_selected_score =>
                    {
                        TrialIntegrity::InvalidEvidence
                    }
                    VerifyRecord::NoReward { .. } => TrialIntegrity::InvalidEvidence,
                    VerifyRecord::Failed(failure)
                        if failure.admission.is_some()
                            && matches!(
                                failure.stage,
                                TrialStage::Provision | TrialStage::Verify
                            ) =>
                    {
                        TrialIntegrity::Valid
                    }
                    VerifyRecord::Failed(_) => TrialIntegrity::InvalidRuntime,
                    VerifyRecord::NotRun {} if agent.stop.needs_verification() => {
                        TrialIntegrity::InvalidEvidence
                    }
                    VerifyRecord::Verified { .. }
                    | VerifyRecord::PatchApplyFailed {}
                    | VerifyRecord::PatchTooLarge { .. }
                    | VerifyRecord::NotRun {} => TrialIntegrity::Valid,
                }
            };
        }
        let (score, comparability) = match reward {
            Some(reward) if integrity == TrialIntegrity::Valid && has_selected_score => (
                TrialScoreState::Verified { reward },
                TrialComparability::Scored,
            ),
            _ => (TrialScoreState::Unavailable, TrialComparability::Unscored),
        };
        Self {
            integrity,
            execution,
            score,
            comparability,
            fidelity,
        }
    }

    pub(super) const fn execution_label(&self) -> &'static str {
        match self.execution {
            TrialExecutionState::Completed => "completed",
            TrialExecutionState::Failed => "failed",
            TrialExecutionState::Truncated => "truncated",
            TrialExecutionState::Cancelled => "cancelled",
        }
    }

    pub(super) const fn integrity_label(&self) -> &'static str {
        match self.integrity {
            TrialIntegrity::Valid => "valid",
            TrialIntegrity::InvalidSource => "invalid_source",
            TrialIntegrity::InvalidProvider => "invalid_provider",
            TrialIntegrity::InvalidRuntime => "invalid_runtime",
            TrialIntegrity::InvalidProtocol => "invalid_protocol",
            TrialIntegrity::InvalidEvidence => "invalid_evidence",
        }
    }
}

const fn provider_integrity(class: ProviderFailureClass) -> TrialIntegrity {
    match class {
        ProviderFailureClass::Refused => TrialIntegrity::Valid,
        ProviderFailureClass::Unavailable
        | ProviderFailureClass::RateLimitExhausted
        | ProviderFailureClass::Malformed
        | ProviderFailureClass::Auth
        | ProviderFailureClass::ModelNotFound
        | ProviderFailureClass::RequestRejected => TrialIntegrity::InvalidProvider,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::core::outcome::ExternalFidelity;
    use crate::model::report::classification::AdmissionFailure;
    use crate::model::wire::trial::record::{NoRewardCause, PatchApply, StageFailure};
    use aiperf_core::model::agent::cancel::CancelSource;
    use aiperf_core::model::agent::limits::AgentLimitKind;
    use aiperf_core::model::agent::trajectory::BlobRef;
    use std::collections::BTreeMap;

    fn agent(stop: AgentStopReason) -> AgentOutcome {
        AgentOutcome {
            stop,
            counters: Default::default(),
            ledger: Default::default(),
            trajectory: None,
            submit_call: None,
            child_fault: None,
        }
    }

    fn verified(reward: f64) -> VerifyRecord {
        VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".to_owned(), reward)]),
            exit_status: 7,
            apply: PatchApply::InPlace,
            reward_digest: "0".repeat(64),
            is_reward_json: true,
        }
    }

    fn project(
        agent: &AgentOutcome,
        verification: &VerifyRecord,
        has_report: bool,
        fidelity: TrialFidelity,
    ) -> NativeOutcomeAxes {
        // Unit marker only; native_records exercises original report sealing.
        let report = has_report.then_some(BlobRef::Stored {
            blob_seq: 0,
            len: 1,
        });
        let (classification, reward) =
            crate::model::wire::trial::record::classification::classify_execution(
                Some(agent),
                verification,
                report,
            );
        NativeOutcomeAxes::from_settlement(
            agent,
            verification,
            classification,
            reward,
            has_report,
            fidelity,
        )
    }

    #[test]
    fn selected_zero_and_nonzero_exit_scores_remain_valid_denominator_members() {
        for reward in [0.0, 1.0] {
            let axes = project(
                &agent(AgentStopReason::Submitted),
                &verified(reward),
                true,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(axes.integrity, TrialIntegrity::Valid);
            assert_eq!(axes.execution, TrialExecutionState::Completed);
            assert_eq!(axes.score, TrialScoreState::Verified { reward });
            assert_eq!(axes.comparability, TrialComparability::Scored);
        }
        let axes = project(
            &agent(AgentStopReason::Submitted),
            &VerifyRecord::PatchApplyFailed {},
            true,
            TrialFidelity::NativeControlled,
        );
        assert_eq!(axes.score, TrialScoreState::Verified { reward: 0.0 });
        assert_eq!(axes.integrity, TrialIntegrity::Valid);
        assert_eq!(axes.comparability, TrialComparability::Scored);
    }

    #[test]
    fn agent_truncation_survives_later_verification_failure_or_timeout() {
        for stop in [
            AgentStopReason::Limit {
                limit: AgentLimitKind::ModelCalls,
            },
            AgentStopReason::ContextOverflow,
        ] {
            let agent = agent(stop);
            let scored = project(
                &agent,
                &verified(1.0),
                true,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(scored.execution, TrialExecutionState::Truncated);
            assert_eq!(scored.comparability, TrialComparability::Scored);
            let no_reward = VerifyRecord::NoReward {
                cause: NoRewardCause::VerifierTimeout,
                exit_status: None,
            };
            let timed_out = project(&agent, &no_reward, false, TrialFidelity::NativeControlled);
            assert_eq!(timed_out.execution, TrialExecutionState::Truncated);
            assert_eq!(timed_out.integrity, TrialIntegrity::InvalidEvidence);
            assert_eq!(timed_out.score, TrialScoreState::Unavailable);
            let failed = VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Verify,
                reason: "fixed fixture failure".to_owned(),
                admission: None,
            });
            let failed = project(&agent, &failed, false, TrialFidelity::NativeControlled);
            assert_eq!(failed.execution, TrialExecutionState::Truncated);
            assert_eq!(failed.integrity, TrialIntegrity::InvalidRuntime);
            let missing_report = project(
                &agent,
                &verified(1.0),
                false,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(missing_report.execution, TrialExecutionState::Truncated);
            assert_eq!(missing_report.integrity, TrialIntegrity::InvalidEvidence);
        }
    }

    #[test]
    fn model_format_exhaustion_and_refusal_are_not_protocol_corruption() {
        for stop in [
            AgentStopReason::FormatErrors { consecutive: 2 },
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Refused,
            },
        ] {
            let axes = project(
                &agent(stop),
                &verified(1.0),
                true,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(axes.execution, TrialExecutionState::Failed);
            assert_eq!(axes.integrity, TrialIntegrity::Valid);
            assert_eq!(axes.score, TrialScoreState::Verified { reward: 1.0 });
            assert_eq!(axes.comparability, TrialComparability::Scored);
        }
    }

    #[test]
    fn original_provider_and_child_faults_precede_diagnostic_grades() {
        for class in [
            ProviderFailureClass::Unavailable,
            ProviderFailureClass::RateLimitExhausted,
            ProviderFailureClass::Malformed,
            ProviderFailureClass::Auth,
            ProviderFailureClass::ModelNotFound,
            ProviderFailureClass::RequestRejected,
        ] {
            let axes = project(
                &agent(AgentStopReason::ProviderFailed { class }),
                &VerifyRecord::NotRun {},
                false,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(axes.execution, TrialExecutionState::Failed);
            assert_eq!(axes.integrity, TrialIntegrity::InvalidProvider);
            assert_eq!(axes.score, TrialScoreState::Unavailable);
            let mut child = agent(AgentStopReason::Submitted);
            child.child_fault = Some(ChildFault::ProviderFailed { class });
            let axes = project(
                &child,
                &verified(1.0),
                true,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(axes.execution, TrialExecutionState::Completed);
            assert_eq!(axes.integrity, TrialIntegrity::InvalidProvider);
            assert_eq!(axes.comparability, TrialComparability::Unscored);
        }
        let mut contradictory = agent(AgentStopReason::Submitted);
        contradictory.child_fault = Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Refused,
        });
        assert_eq!(
            project(
                &contradictory,
                &verified(1.0),
                true,
                TrialFidelity::NativeControlled
            )
            .integrity,
            TrialIntegrity::InvalidEvidence
        );
    }

    #[test]
    fn cancellation_and_clean_admission_do_not_invent_runtime_loss_or_score() {
        let cancelled = project(
            &agent(AgentStopReason::Cancelled {
                source: CancelSource::Operator,
            }),
            &VerifyRecord::NotRun {},
            false,
            TrialFidelity::NativeControlled,
        );
        assert_eq!(cancelled.execution, TrialExecutionState::Cancelled);
        assert_eq!(cancelled.integrity, TrialIntegrity::Valid);
        assert_eq!(cancelled.score, TrialScoreState::Unavailable);
        for admission in [AdmissionFailure::Exhausted, AdmissionFailure::Refused] {
            let verification = VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Verify,
                reason: "fixed admission fixture".to_owned(),
                admission: Some(admission),
            });
            let axes = project(
                &agent(AgentStopReason::Submitted),
                &verification,
                false,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(axes.execution, TrialExecutionState::Completed);
            assert_eq!(axes.integrity, TrialIntegrity::Valid);
            assert_eq!(axes.score, TrialScoreState::Unavailable);
            assert_eq!(axes.comparability, TrialComparability::Unscored);
        }
    }

    #[test]
    fn missing_scalar_or_report_cannot_be_promoted_to_a_zero_score() {
        let mut missing_scalar = verified(1.0);
        let VerifyRecord::Verified { metrics, .. } = &mut missing_scalar else {
            panic!("unexpected test case")
        };
        metrics.clear();
        for (verification, report) in [
            (missing_scalar, true),
            (verified(1.0), false),
            (verified(f64::NAN), true),
            (verified(f64::INFINITY), true),
            (verified(f64::NEG_INFINITY), true),
        ] {
            let axes = project(
                &agent(AgentStopReason::Submitted),
                &verification,
                report,
                TrialFidelity::NativeControlled,
            );
            assert_eq!(axes.integrity, TrialIntegrity::InvalidEvidence);
            assert_eq!(axes.score, TrialScoreState::Unavailable);
            assert_eq!(axes.comparability, TrialComparability::Unscored);
        }
    }

    #[test]
    fn unqualified_route_provenance_cannot_acquire_native_fidelity() {
        for fidelity in [
            TrialFidelity::Unspecified,
            TrialFidelity::ExternallyDriven(ExternalFidelity::ObservedProxy),
            TrialFidelity::ExternallyDriven(ExternalFidelity::Missing),
        ] {
            let axes = project(
                &agent(AgentStopReason::Submitted),
                &verified(1.0),
                true,
                fidelity,
            );
            assert_eq!(axes.fidelity, fidelity);
            assert_eq!(axes.integrity, TrialIntegrity::InvalidEvidence);
            assert_eq!(axes.comparability, TrialComparability::Unscored);
            assert_eq!(axes.score, TrialScoreState::Unavailable);
        }
    }
}
