// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original witness bytes and held publication, not journal or provider proof.

use super::*;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::PatchApply;
use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
use crate::model::wire::trial::stage::TrialStage;
use aiperf_core::model::agent::tool::ToolTermination;

fn step() -> StepKey {
    StepKey {
        attempt: TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "profile".into(),
                task_id: "task".into(),
                repetition_index: 0,
            },
            trial_index: 0,
        },
        plan_digest: "a".repeat(64),
        ordinal: 0,
    }
}

#[test]
fn exact_original_verification_is_not_replaced_by_strategy_metrics() {
    let mut record = TrialRecord::failed(TrialStage::Verify, "fixture");
    record.verification = VerifyRecord::Verified {
        metrics: [("reward".to_owned(), 1.0)].into(),
        exit_status: 7,
        apply: PatchApply::InPlace,
        reward_digest: "original reward digest".into(),
        is_reward_json: true,
    };
    assert!(payload(&step(), 3, &record, None, None).is_err());
    // A descriptive reference for shape coverage, not a fabricated report seal.
    let report = Some(BlobRef::Stored {
        blob_seq: 0,
        len: 100,
    });
    let (bytes, reference) = payload(&step(), 3, &record, report, None).unwrap();
    let witness: StepVerificationWitness = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(witness.verification, record.verification);
    assert_eq!(witness.report, report);
    assert_eq!(witness.generation, 3);
    assert_eq!(reference.sha256, format!("{:x}", Sha256::digest(&bytes)));
    assert_eq!(
        reference.record.as_str(),
        "trials/profile/task/rep-0/trial-0/verify-3/verification.json"
    );
}

#[test]
fn reference_witness_copies_only_original_observation_and_preserves_absence() {
    let mut record = TrialRecord::failed(TrialStage::Oracle, "original failure");
    let (bytes, _) = payload(&step(), 0, &record, None, None).unwrap();
    let encoded: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(encoded.get("reference_solution").is_none());
    let decoded: StepVerificationWitness = serde_json::from_value(encoded).unwrap();
    assert!(decoded.reference_solution.is_none());
    for observation in [
        ReferenceSolutionRecord::MissingSolution {},
        ReferenceSolutionRecord::AllowanceExpired {},
        ReferenceSolutionRecord::Terminated {
            termination: ToolTermination::Exited { code: 17 },
        },
        ReferenceSolutionRecord::Terminated {
            termination: ToolTermination::Interrupted,
        },
    ] {
        record.reference_solution = Some(observation);
        let (bytes, _) = payload(&step(), 0, &record, None, None).unwrap();
        let witness: StepVerificationWitness = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(witness.reference_solution, record.reference_solution);
        assert_eq!(witness.verification, record.verification);
        assert!(witness.stop.is_none());
        assert!(witness.agent.is_none());
        assert!(witness.agent_failure.is_none());
    }
}

#[cfg(unix)]
#[test]
fn held_witness_publication_survives_generation_label_replacement() {
    let root = tempfile::tempdir().unwrap();
    let label = root.path().join("verify-0");
    std::fs::create_dir(&label).unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
    let original = root.path().join("original");
    std::fs::rename(&label, &original).unwrap();
    std::fs::create_dir(&label).unwrap();
    let record = TrialRecord::failed(TrialStage::Verify, "original failure");
    let reference = write_at(&held, &step(), 0, &record, None, None).unwrap();
    let bytes = std::fs::read(original.join(VERIFICATION_RECORD)).unwrap();
    assert_eq!(reference.sha256, format!("{:x}", Sha256::digest(&bytes)));
    let witness: StepVerificationWitness = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(witness.verification, record.verification);
    assert!(!label.join(VERIFICATION_RECORD).exists());
    assert!(write_at(&held, &step(), 0, &record, None, None).is_err());
    assert_eq!(
        std::fs::read(original.join(VERIFICATION_RECORD)).unwrap(),
        bytes
    );
}
