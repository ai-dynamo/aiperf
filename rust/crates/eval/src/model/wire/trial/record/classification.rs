// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Classification of original retained verification observations.
//! These projections do not mint runtime, grading, report-seal or journal authority.

use crate::model::report::classification::{
    NotRunReason, TrialClassification, VerificationOutcome, VerifierFailure, classify_trial,
};
use crate::model::report::vocabulary::{Authority, FiniteScore};
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::BlobRef;

use super::{StageFailure, TrialStage, VerifyRecord};

/// Maps one execution onto the typed classification. `report` is the
/// sealed verifier report, present exactly when the verification produced a
/// reward.
pub fn classify_execution(
    agent: Option<&AgentOutcome>,
    verification: &VerifyRecord,
    report: Option<BlobRef>,
) -> (TrialClassification, Option<f64>) {
    let outcome = match (verification, report) {
        (VerifyRecord::Verified { metrics, .. }, Some(report)) => {
            match metrics
                .get("reward")
                .copied()
                .and_then(|reward| FiniteScore::try_from(reward).ok())
            {
                Some(reward) => VerificationOutcome::Verified {
                    reward,
                    authority: Authority::AiperfVerified,
                    report: Some(report),
                },
                // A verifier that wrote no scalar `reward` (a multi-key or
                // empty reward document, both valid Harbor verdicts)
                // established no native score: excluded evidence, never a 0.
                // Harbor scores every numeric key / counts the trial 0; that
                // divergence is labeled in the report's caveats and the
                // complete reward object still feeds the dataset-metrics
                // reducers (Harbor parity), keyed off this exclusion.
                None => VerificationOutcome::Verified {
                    reward: FiniteScore::ZERO,
                    authority: Authority::Unverified,
                    report: Some(report),
                },
            }
        }
        (VerifyRecord::PatchTooLarge { .. } | VerifyRecord::PatchApplyFailed {}, Some(report)) => {
            VerificationOutcome::Verified {
                reward: FiniteScore::ZERO,
                authority: Authority::AiperfVerified,
                report: Some(report),
            }
        }
        // A reward-bearing terminal whose report could not be sealed is an
        // evidence-storage fault.
        (
            VerifyRecord::Verified { .. }
            | VerifyRecord::PatchTooLarge { .. }
            | VerifyRecord::PatchApplyFailed {},
            None,
        ) => VerificationOutcome::VerifierFailed {
            failure: VerifierFailure::EvidenceStorage,
        },
        (VerifyRecord::NoReward { .. }, _) => VerificationOutcome::NoReward,
        (VerifyRecord::NotRun {}, _) => VerificationOutcome::NotRun {
            reason: NotRunReason::NoVerifierInput,
        },
        (
            VerifyRecord::Failed(StageFailure {
                stage: TrialStage::Provision | TrialStage::Verify,
                admission: Some(cause),
                ..
            }),
            _,
        ) => VerificationOutcome::NotRun {
            reason: (*cause).into(),
        },
        (VerifyRecord::Failed(failure), _) => match failure.stage {
            TrialStage::Provision | TrialStage::Agent if agent.is_none() => {
                VerificationOutcome::NotRun {
                    reason: NotRunReason::EnvironmentOpen,
                }
            }
            // A freeze-stage failure means the frozen-workspace evidence could
            // not be established; it does not prove the container was lost.
            TrialStage::Freeze => VerificationOutcome::VerifierFailed {
                failure: VerifierFailure::FreezeFailed,
            },
            _ => VerificationOutcome::VerifierFailed {
                failure: VerifierFailure::ContainerLost,
            },
        },
    };
    let classification = classify_trial(agent, &outcome);
    let reward = match (&classification, &outcome) {
        (TrialClassification::Scored { .. }, VerificationOutcome::Verified { reward, .. }) => {
            Some(reward.get())
        }
        _ => None,
    };
    (classification, reward)
}

/// Classifies the distinct sealed parent result without rewriting its final
/// constituent's verifier, and without treating an absent result as no program.
pub fn classify_program_execution(
    agent: Option<&AgentOutcome>,
    final_verification: &VerifyRecord,
    program: &crate::model::wire::step::result::ProgramAggregate,
    report: Option<BlobRef>,
) -> (TrialClassification, Option<f64>) {
    if matches!(
        final_verification,
        VerifyRecord::Failed(_) | VerifyRecord::NoReward { .. }
    ) {
        return classify_execution(agent, final_verification, report);
    }
    if !program.settled {
        return (
            classify_trial(
                agent,
                &VerificationOutcome::VerifierFailed {
                    failure: VerifierFailure::EvidenceStorage,
                },
            ),
            None,
        );
    }
    let verification = match (&program.reward, report) {
        (Some(_), None) => VerificationOutcome::VerifierFailed {
            failure: VerifierFailure::EvidenceStorage,
        },
        (Some(document), Some(report)) => {
            match document
                .metrics
                .get("reward")
                .copied()
                .and_then(|value| FiniteScore::try_from(value).ok())
            {
                Some(reward) => VerificationOutcome::Verified {
                    reward,
                    authority: Authority::AiperfVerified,
                    report: Some(report),
                },
                None => VerificationOutcome::Verified {
                    reward: FiniteScore::ZERO,
                    authority: Authority::Unverified,
                    report: Some(report),
                },
            }
        }
        (None, _) => VerificationOutcome::NoReward,
    };
    let classification = classify_trial(agent, &verification);
    let reward = match (&classification, &verification) {
        (TrialClassification::Scored { .. }, VerificationOutcome::Verified { reward, .. }) => {
            Some(reward.get())
        }
        _ => None,
    };
    (classification, reward)
}
