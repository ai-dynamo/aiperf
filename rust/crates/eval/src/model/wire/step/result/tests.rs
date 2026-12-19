// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive shape/selection controls, not runtime or durable-publication proof.

use super::*;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::verifier::RewardDocument;

fn reward(value: f64) -> RewardDocument {
    RewardDocument::new([("reward".to_owned(), value)].into()).unwrap()
}

fn aggregate(settled: bool, strategy: &str) -> ProgramAggregate {
    let trial = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "m".into(),
            task_id: "task".into(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    ProgramAggregate {
        schema: "aiperf.eval.program-aggregate/1".into(),
        trial: trial.clone(),
        plan_digest: "a".repeat(64),
        strategy: strategy.into(),
        required_steps: 2,
        settled,
        steps: (0..2)
            .map(|ordinal| ProgramStepWitness {
                step: StepKey {
                    attempt: trial.clone(),
                    plan_digest: "a".repeat(64),
                    ordinal,
                },
                record: trial
                    .directory()
                    .join(&format!("verify-{ordinal}"))
                    .unwrap()
                    .join("verification.json")
                    .unwrap(),
                sha256: "b".repeat(64),
            })
            .collect(),
        reward: None,
        diagnostic_reward: None,
    }
}

#[test]
fn failed_mean_keeps_prior_verified_reward_only_as_diagnostic() {
    let mut program = aggregate(false, "mean");
    let rewards = [Some(reward(1.0)), None];
    program.diagnostic_reward = program.select_diagnostic(&rewards).unwrap();
    assert_eq!(program.diagnostic_reward, Some(reward(1.0)));
    assert_eq!(program.select(&rewards).unwrap(), None);
    assert_eq!(program.reward, None);
    assert!(program.validate().is_ok());
}

#[test]
fn settled_mean_has_distinct_strategy_result_and_no_failure_diagnostic() {
    let mut program = aggregate(true, "mean");
    let rewards = [Some(reward(0.0)), Some(reward(1.0))];
    program.reward = program.select(&rewards).unwrap();
    assert_eq!(program.reward, Some(reward(0.5)));
    assert_eq!(program.select_diagnostic(&rewards).unwrap(), None);
    program.diagnostic_reward = Some(reward(1.0));
    assert!(program.validate().is_err());
}

#[test]
fn first_failure_and_final_strategy_do_not_invent_a_partial_mean() {
    let program = aggregate(false, "mean");
    assert_eq!(program.select_diagnostic(&[None, None]).unwrap(), None);
    let program = aggregate(false, "final");
    assert_eq!(
        program
            .select_diagnostic(&[Some(reward(1.0)), None])
            .unwrap(),
        None
    );
    assert_eq!(program.select(&[Some(reward(1.0)), None]).unwrap(), None);
}

#[test]
fn diagnostic_rewards_require_the_original_witness_coverage() {
    let program = aggregate(false, "mean");
    assert!(program.select_diagnostic(&[Some(reward(1.0))]).is_err());
}

#[test]
fn historical_absent_diagnostic_stays_unrecorded() {
    let original = aggregate(false, "mean");
    let value = serde_json::to_value(&original).unwrap();
    assert!(value.get("diagnostic_reward").is_none());
    let decoded: ProgramAggregate = serde_json::from_value(value).unwrap();
    assert!(decoded.diagnostic_reward.is_none());
    assert!(decoded.reward.is_none());
    assert!(decoded.validate().is_ok());
}

#[test]
fn selected_mean_cannot_override_final_no_reward_classification() {
    use crate::model::wire::trial::record::classification::classify_program_execution;
    use crate::model::wire::trial::record::{NoRewardCause, VerifyRecord};
    use aiperf_core::model::agent::trajectory::BlobRef;

    let mut program = aggregate(true, "mean");
    program.reward = program.select(&[Some(reward(1.0)), None]).unwrap();
    assert_eq!(program.reward, Some(reward(1.0)));
    for cause in [
        NoRewardCause::RewardAbsent,
        NoRewardCause::RewardInvalid,
        NoRewardCause::VerifierTimeout,
    ] {
        let final_verification = VerifyRecord::NoReward {
            cause,
            exit_status: Some(0),
        };
        let original = final_verification.clone();
        let (classification, selected) = classify_program_execution(
            None,
            &final_verification,
            &program,
            Some(BlobRef::Stored {
                blob_seq: 0,
                len: 1,
            }),
        );
        assert!(matches!(
            classification,
            crate::model::report::classification::TrialClassification::Excluded { .. }
        ));
        assert_eq!(selected, None);
        let mut failed_program = aggregate(false, "mean");
        failed_program.diagnostic_reward = failed_program
            .select_diagnostic(&[Some(reward(1.0)), None])
            .unwrap();
        assert_eq!(failed_program.diagnostic_reward, Some(reward(1.0)));
        assert_eq!(
            classify_program_execution(None, &final_verification, &failed_program, None).1,
            None
        );
        assert_eq!(final_verification, original);
        assert_eq!(final_verification.reward(), None);
    }
}

#[test]
fn final_absence_and_failed_mean_remain_unscored() {
    use crate::model::wire::trial::record::classification::classify_program_execution;
    use crate::model::wire::trial::record::{NoRewardCause, StageFailure, VerifyRecord};
    use crate::model::wire::trial::stage::TrialStage;
    use aiperf_core::model::agent::trajectory::BlobRef;

    let no_reward = VerifyRecord::NoReward {
        cause: NoRewardCause::RewardAbsent,
        exit_status: Some(0),
    };
    let mut final_program = aggregate(true, "final");
    final_program.reward = final_program.select(&[Some(reward(1.0)), None]).unwrap();
    assert_eq!(
        classify_program_execution(None, &no_reward, &final_program, None).1,
        None
    );
    let mut failed_program = aggregate(false, "mean");
    failed_program.diagnostic_reward = failed_program
        .select_diagnostic(&[Some(reward(1.0)), None])
        .unwrap();
    let failure = VerifyRecord::Failed(StageFailure {
        stage: TrialStage::Verify,
        reason: "original verifier failure".into(),
        admission: None,
    });
    let original = failure.clone();
    let (classification, selected) = classify_program_execution(
        None,
        &failure,
        &failed_program,
        Some(BlobRef::Stored {
            blob_seq: 0,
            len: 1,
        }),
    );
    assert!(matches!(
        classification,
        crate::model::report::classification::TrialClassification::InfrastructureFailed { .. }
    ));
    assert_eq!(selected, None);
    assert_eq!(failed_program.diagnostic_reward, Some(reward(1.0)));
    assert_eq!(failure, original);
}
