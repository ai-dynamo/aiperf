// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original held producer/reader controls; these fixtures grant no live-state custody.

use super::*;
use crate::model::wire::step::identity::StepKey;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::record::PatchApply;
use crate::model::wire::trial::stage::TrialStage;

async fn original() -> (tempfile::TempDir, TrialDirectory, StepSealRecord) {
    let (clock, worker) = super::super::codec_tests::worker();
    let svc = worker.services(&clock);

    let root = tempfile::tempdir().unwrap();
    let key = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    std::fs::create_dir_all(root.path().join(key.directory().as_str())).unwrap();
    let custody = aiperf_core::fsio::artifact_file::open_run_directory(root.path()).unwrap();
    let trial = TrialDirectory::hold_for_test(&key, root.path(), &custody);
    let step = StepKey {
        attempt: key,
        plan_digest: "1".repeat(64),
        ordinal: 0,
    };
    let directories = vec![super::super::StepDirectory::create(&trial, 0).unwrap()];
    let mut record = crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "fixture");
    record.image_id = Some("original-image".to_owned());
    record.reference_solution = Some(crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord::AllowanceExpired {});
    let capture =
        super::super::EvalRunStepFreeze::new(&trial, &step.plan_digest, &directories, &svc, None)
            .freeze_step_artifacts(&step, &record)
            .await
            .unwrap();
    let seal = StepSealRecord::new(
        step,
        "descriptive".to_owned(),
        capture,
        aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"original-source"),
    );
    worker.close().await;
    (root, trial, seal)
}

#[tokio::test(flavor = "current_thread")]
async fn frozen_input_reader_joins_original_seal_and_held_attempt() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (root, trial, seal) = original().await;
            let label = trial.path().to_path_buf();
            std::fs::rename(&label, root.path().join("original-trial")).unwrap();
            std::fs::create_dir(&label).unwrap();
            let (_, inputs) = frozen_inputs(&trial, &seal, &seal.step.plan_digest).unwrap();
            assert_eq!(inputs.inputs.image_id.as_deref(), Some("original-image"));
            assert!(!label.join("step-0").exists());
            let mut foreign = seal.clone();
            foreign.input_seal.descriptor.sha256[0] ^= 1;
            assert!(frozen_inputs(&trial, &foreign, &foreign.step.plan_digest).is_err());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn frozen_reader_compares_replay_half_and_schema_not_only_artifacts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::model::wire::fresh_replay::{FreshReplaySeal, StepInputSeal};
            let (_root, trial, seal) = original().await;
            let (directory, retained) =
                frozen_inputs(&trial, &seal, &seal.step.plan_digest).unwrap();
            assert!(retained.fresh_replay.is_none());
            let path = directory.path.join("frozen-inputs.json");
            let original_bytes = std::fs::read(&path).unwrap();
            // Descriptive corruption only: this is deliberately not qualified replay data.
            let replay = FreshReplaySeal {
                descriptor: seal.input_seal.descriptor.clone(),
            };
            let changed_seal = StepSealRecord::new(
                seal.step.clone(),
                seal.name.clone(),
                StepInputSeal {
                    artifacts: seal.input_seal.clone(),
                    fresh_replay: Some(replay.clone()),
                },
                seal.verifier.clone(),
            );
            assert!(frozen_inputs(&trial, &changed_seal, &seal.step.plan_digest).is_err());
            let mut changed: serde_json::Value = serde_json::from_slice(&original_bytes).unwrap();
            changed["fresh_replay"] = serde_json::to_value(&replay).unwrap();
            std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            assert!(frozen_inputs(&trial, &seal, &seal.step.plan_digest).is_err());
            assert!(frozen_inputs(&trial, &changed_seal, &seal.step.plan_digest).is_err());
            changed["schema"] = serde_json::json!("aiperf.eval.frozen-step-inputs/2");
            std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            let (_, joined) = frozen_inputs(&trial, &changed_seal, &seal.step.plan_digest).unwrap();
            assert_eq!(joined.seal(), Some(changed_seal.inputs()));
            // Equality of passive descriptions is not admission through the held codec.
            changed.as_object_mut().unwrap().remove("fresh_replay");
            std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            assert!(frozen_inputs(&trial, &changed_seal, &seal.step.plan_digest).is_err());
            std::fs::write(path, original_bytes).unwrap();
            assert!(frozen_inputs(&trial, &seal, &seal.step.plan_digest).is_ok());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn frozen_reference_observation_is_preserved_without_native_inference() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
            let (_root, trial, seal) = original().await;
            let (directory, inputs) = frozen_inputs(&trial, &seal, &seal.step.plan_digest).unwrap();
            let record = retained_record(&inputs, VerifyRecord::NotRun {});
            assert_eq!(
                record.reference_solution,
                Some(ReferenceSolutionRecord::AllowanceExpired {})
            );
            assert!(record.agent.is_none());
            let bytes = std::fs::read(directory.path.join("frozen-inputs.json")).unwrap();
            let mut unrecorded: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            unrecorded
                .as_object_mut()
                .unwrap()
                .remove("reference_solution");
            let unrecorded: FrozenStepInputs = serde_json::from_value(unrecorded).unwrap();
            assert!(
                retained_record(&unrecorded, VerifyRecord::NotRun {})
                    .reference_solution
                    .is_none()
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn recovery_witness_reader_checks_actual_report_and_closure_scalar() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_root, trial, seal) = original().await;
            let mut record = crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "fixture");
            record.verification = VerifyRecord::Verified {
                metrics: std::collections::BTreeMap::from([("reward".to_owned(), 1.0)]),
                exit_status: 0,
                apply: PatchApply::Artifacts,
                reward_digest: "original-reward".to_owned(),
                is_reward_json: true,
            };
            let verify = VerifyDirectory::create(&trial, "verify-2").unwrap();
            let witness =
                super::super::publish_verification_witness(&verify, &seal.step, 2, &record, None)
                    .unwrap();
            let mut closure = StepClosureRecord::new(
                seal.step.clone(),
                witness.record,
                Some(1.0),
                StepClosure::Closed {},
            );
            let read = read_witness(&trial, &seal, &closure).unwrap();
            assert_eq!(read.original.verification, record.verification);
            closure.reward = Some(0.0);
            assert!(read_witness(&trial, &seal, &closure).is_err());
            closure.reward = Some(1.0);
            let witness_path = verify
                .path()
                .join(crate::runs::scheduler::trial_worker::VERIFICATION_RECORD);
            let original_witness = std::fs::read(&witness_path).unwrap();
            let mut changed: serde_json::Value = serde_json::from_slice(&original_witness).unwrap();
            changed["verification"]["reward_digest"] =
                serde_json::json!("different selected reward-file digest");
            std::fs::write(&witness_path, serde_json::to_vec(&changed).unwrap()).unwrap();
            assert!(read_witness(&trial, &seal, &closure).is_err());
            std::fs::write(&witness_path, original_witness).unwrap();
            assert!(read_witness(&trial, &seal, &closure).is_ok());
            let payload = serde_json::to_vec(&record.verification).unwrap();
            let blob = verify
                .path()
                .join("blobs")
                .join(format!("{:x}", Sha256::digest(&payload)));
            std::fs::write(blob, b"different original report").unwrap();
            assert!(read_witness(&trial, &seal, &closure).is_err());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn fresh_generation_reservation_keeps_interrupted_entries_and_rejects_symlinks() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (root, trial, _) = original().await;
            std::fs::create_dir(trial.path().join("verify-1")).unwrap();
            let (generation, directory) = VerifyDirectory::reserve(&trial, 1).unwrap();
            assert_eq!(generation, 2);
            assert_eq!(directory.path(), trial.path().join("verify-2"));
            assert!(trial.path().join("verify-1").is_dir());
            std::os::unix::fs::symlink(root.path(), trial.path().join("verify-3")).unwrap();
            assert!(VerifyDirectory::reserve(&trial, 3).is_err());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_threshold_scope_never_follows_a_new_pass_reward() {
    tokio::task::LocalSet::new().run_until(async {

    for (threshold, changed_reward, expected_complete) in [(0.5, 0.0, false), (1.5, 2.0, true)] {
        let (_root, trial, seal) = original().await;
        let policy = crate::runs::scheduler::driver::ProgramRecoveryPolicy {
            authorities:
                vec![crate::model::core::verification::VerificationAuthority::DeclaredArtifacts; 2],
            gates: vec![
                Some(crate::model::wire::plan::StepMinReward::reward(threshold).unwrap()),
                None,
            ],
            source: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"original-source"),
        };
        let mut steps = crate::runs::scheduler::driver::ReplaySteps::default();
        steps.sealed.insert(0, seal.clone());
        for (generation, reward) in [(0, 1.0), (2, changed_reward)] {
            let mut record =
                crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "fixture");
            record.verification = VerifyRecord::Verified {
                metrics: std::collections::BTreeMap::from([("reward".to_owned(), reward)]),
                exit_status: 0,
                apply: PatchApply::Artifacts,
                reward_digest: format!("original-{generation}"),
                is_reward_json: true,
            };
            let verify =
                VerifyDirectory::create(&trial, &format!("verify-{generation}")).unwrap();
            let witness = super::super::publish_verification_witness(
                &verify, &seal.step, generation, &record, None,
            )
            .unwrap();
            let closure = StepClosureRecord::new(
                seal.step.clone(),
                witness.record,
                Some(reward),
                StepClosure::Closed {},
            );
            if generation == 0 {
                steps.original_closed.insert(0, closure.clone());
            }
            steps.closed.insert(0, closure);
            assert_eq!(
                original_inputs_complete(&trial, &policy, &steps).unwrap(),
                expected_complete
            );
        }
    }

}).await;
}

#[tokio::test(flavor = "current_thread")]
async fn unsealed_session_retains_original_terminal_option_without_native_inference() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::model::wire::trial::record::{
                OrdinaryAgentFailure, OrdinaryAgentFailureKind, StageFailure,
            };
            let (root, trial, seal) = original().await;
            let mut step = seal.step.clone();
            step.ordinal = 1;
            let directory =
                StepDirectory::create(&trial, usize::try_from(step.ordinal).unwrap()).unwrap();
            let session = crate::runs::scheduler::trial_worker::Session::Injected(Box::new(
                crate::runs::scheduler::step_program::tests::RowsOnlySession(vec![
                    b"{\"observed\":true}".to_vec(),
                ]),
            ));
            let finished = session.finish(true).await.unwrap();

            let mut original = crate::runs::trial::TrialRecord::failed(
                TrialStage::Agent,
                "actual fixture exception",
            );
            original.verification = VerifyRecord::NotRun {};
            original.agent_failure = Some(OrdinaryAgentFailure {
                kind: OrdinaryAgentFailureKind::Other,
                failure: StageFailure {
                    stage: TrialStage::Agent,
                    reason: "actual fixture exception".to_owned(),
                    admission: None,
                },
            });
            let path =
                super::super::publish_session(&directory, &step, &finished, &original).unwrap();
            let bytes = std::fs::read(directory.path.join(StepKey::SESSION_RECORD_FILE)).unwrap();
            let label = trial.path().to_path_buf();
            std::fs::rename(&label, root.path().join("original-trial")).unwrap();
            std::fs::create_dir(&label).unwrap();
            let observed = unsealed_session(&trial, &step, &path).unwrap();
            assert_eq!(observed.verification.as_ref(), Some(&original.verification));
            assert_eq!(observed.agent_failure, original.agent_failure);
            assert!(observed.agent.is_none());
            assert!(observed.reference_solution.is_none());
            assert!(
                unsealed_session(&trial, &step, &seal.step.session_record_path().unwrap()).is_err()
            );
            let mut foreign = step.clone();
            foreign.plan_digest = "2".repeat(64);
            assert!(unsealed_session(&trial, &foreign, &path).is_err());
            let mut unrecorded: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            for name in ["verification", "agent_failure", "reference_solution"] {
                unrecorded.as_object_mut().unwrap().remove(name);
            }
            let unrecorded: super::super::StepSessionDocument =
                serde_json::from_value(unrecorded).unwrap();
            assert!(unrecorded.verification.is_none());
            assert!(unrecorded.agent_failure.is_none());
            assert!(unrecorded.reference_solution.is_none());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn actual_not_run_readback_keeps_absent_authority_without_admitting_new_grading() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::model::core::verification::VerificationAuthority;
            let (_root, trial, seal) = original().await;
            let (_, mut inputs) = frozen_inputs(&trial, &seal, &seal.step.plan_digest).unwrap();
            let mut record = crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "fixture");
            record.verification = VerifyRecord::NotRun {};
            let verify = VerifyDirectory::create(&trial, "verify-2").unwrap();
            let witness =
                super::super::publish_verification_witness(&verify, &seal.step, 2, &record, None)
                    .unwrap();
            let closure = StepClosureRecord::new(
                seal.step.clone(),
                witness.record,
                None,
                StepClosure::Closed {},
            );
            let observed = read_witness(&trial, &seal, &closure).unwrap();
            assert_eq!(
                readback_authority(&inputs, &observed, VerificationAuthority::DeclaredArtifacts),
                None
            );
            assert!(matches!(
                retained_record(&inputs, observed.original.verification.clone()).verification,
                VerifyRecord::NotRun {}
            ));
            inputs.inputs.verification_authority = Some(VerificationAuthority::FrozenPatch);
            assert_eq!(
                readback_authority(&inputs, &observed, VerificationAuthority::FrozenPatch),
                Some(VerificationAuthority::FrozenPatch)
            );
            // An actual failed verifier is not passive clean-disabled readback.
            inputs.inputs.verification_authority = None;
            record.verification =
                VerifyRecord::Failed(crate::model::wire::trial::record::StageFailure {
                    stage: TrialStage::Verify,
                    reason: "actual failure".into(),
                    admission: None,
                });
            let verify = VerifyDirectory::create(&trial, "verify-3").unwrap();
            let witness =
                super::super::publish_verification_witness(&verify, &seal.step, 3, &record, None)
                    .unwrap();
            let closure = StepClosureRecord::new(
                seal.step.clone(),
                witness.record,
                None,
                StepClosure::Closed {},
            );
            let observed = read_witness(&trial, &seal, &closure).unwrap();
            assert_eq!(
                readback_authority(&inputs, &observed, VerificationAuthority::DeclaredArtifacts),
                Some(VerificationAuthority::DeclaredArtifacts)
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unavailable_later_step_keeps_none_or_its_own_failure_not_an_earlier_grade() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_root, trial, seal) = original().await;
            let record = crate::runs::trial::TrialRecord::failed(TrialStage::Verify, "fixture");

            let (_, inputs) = frozen_inputs(&trial, &seal, &seal.step.plan_digest).unwrap();
            assert_eq!(
                unavailable_record(&inputs, None).verification,
                VerifyRecord::NotRun {}
            );
            let verify = VerifyDirectory::create(&trial, "verify-2").unwrap();
            let witness =
                super::super::publish_verification_witness(&verify, &seal.step, 2, &record, None)
                    .unwrap();
            let closure = StepClosureRecord::new(
                seal.step.clone(),
                witness.record,
                None,
                StepClosure::Failed {
                    cause: aiperf_core::model::agent::stop::InfrastructureCause::FreezeFailed,
                },
            );
            let observed = read_witness(&trial, &seal, &closure).unwrap();
            assert_eq!(
                unavailable_record(&inputs, Some(&observed)).verification,
                record.verification
            );
            assert!(observed.reward.is_none());
        })
        .await;
}
