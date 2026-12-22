// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publication-port IO controls, not successful Oracle execution or grading proof.

use super::*;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::record::NoRewardCause;
use crate::runs::journal::read_journal;
use crate::runs::trial::fake::{FakeContainerState, FakeScript};
use crate::runs::trial::{
    HarborWorker, LocalProvider, StepArtifactFreeze as _, StepVerificationPublisher as _,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::cancel::CancelSource;

fn trial() -> TrialKey {
    TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "oracle".into(),
            task_id: "member-0".into(),
            repetition_index: 0,
        },
        trial_index: 0,
    }
}

fn step() -> StepKey {
    StepKey {
        attempt: trial(),
        plan_digest: "a".repeat(64),
        ordinal: 0,
    }
}

fn no_reward() -> TrialRecord {
    let mut record = TrialRecord::failed(TrialStage::Verify, "passive publication fixture");
    record.verification = VerifyRecord::NoReward {
        cause: NoRewardCause::RewardAbsent,
        exit_status: Some(0),
    };
    record
}

#[tokio::test(flavor = "current_thread")]
async fn original_capture_witness_and_journal_must_land_before_closure_ack() {
    tokio::task::LocalSet::new().run_until(async {
    let root = tempfile::tempdir().unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
    let bindings = crate::runs::trial::eligibility::tests::prepared_program_bindings(2);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let state = FakeContainerState::new(FakeScript::default());
    let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
    let services = worker.services(&clock);
    let cancellation = CancelLatch::new();
    let mut publications = OraclePublications::create(
        &held, root.path(), trial(), &step().plan_digest, &bindings, &services, Some(&cancellation),
    ).unwrap();
    let record = no_reward();
    assert!(
        publications
            .witness
            .publish_witness(&step(), &record)
            .await
            .is_err()
    );
    assert!(!root.path().join("verify-0/verification.json").exists());
    let captured = publications
        .freeze
        .freeze_step_artifacts(&step(), &record)
        .await
        .unwrap();
    assert!(
        root.path()
            .join("step-0/verification-input/artifacts/descriptor.json")
            .exists()
    );
    let seal = StepSealRecord::new(step(), "step-0".into(), captured, publications.verifier());
    let before = std::fs::read(root.path().join("journal.jsonl")).unwrap();
    let mut altered = seal.inputs();
    altered.fresh_replay = Some(crate::model::wire::fresh_replay::FreshReplaySeal {
        descriptor: crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity {
            length: 1,
            sha256: [1; 32],
        },
    });
    let foreign_replay =
        StepSealRecord::new(step(), "step-0".into(), altered, publications.verifier());
    assert!(
        publications
            .sink
            .publish_seal(foreign_replay)
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::read(root.path().join("journal.jsonl")).unwrap(),
        before
    );
    let mut foreign = seal.clone();
    foreign.name = "not-the-original-step".into();
    assert!(publications.sink.publish_seal(foreign).await.is_err());
    assert_eq!(
        std::fs::read(root.path().join("journal.jsonl")).unwrap(),
        before
    );
    publications.sink.publish_seal(seal).await.unwrap();
    let witness = publications
        .witness
        .publish_witness(&step(), &record)
        .await
        .unwrap();
    let before = std::fs::read(root.path().join("journal.jsonl")).unwrap();
    let mut closure = StepClosureRecord::new(step(), witness, Some(1.0), StepClosure::Closed {});
    assert!(
        publications
            .sink
            .publish_closure(closure.clone())
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::read(root.path().join("journal.jsonl")).unwrap(),
        before
    );
    closure.reward = None;
    publications
        .sink
        .publish_closure(closure.clone())
        .await
        .unwrap();
    let closed = publications.closed_witnesses().unwrap();
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].record, closure.record);
    let records = read_journal(&root.path().join("journal.jsonl")).unwrap();
    assert!(
        matches!(&records.last().unwrap().event, EvalJournalEvent::StepClosed { closure: actual } if actual == &closure)
    );
    assert!(
        !records
            .iter()
            .any(|record| matches!(record.event, EvalJournalEvent::TrialFinished { .. }))
    );
    assert!(publications.sink.publish_closure(closure).await.is_err());
    publications.finish_journal(false).unwrap();
    assert!(publications.finish_journal(false).is_err());
    drop(publications);
    worker.close().await;
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_returned_cleanup_and_patch_bytes_do_not_rewrite_verifier_witness() {
    use crate::model::wire::trial::record::reference_solution::ReferenceSolutionRecord;
    use crate::runs::trial::{FrozenPatch, OracleRun, StepProgramError};
    use aiperf_core::model::agent::tool::ToolTermination;
    use sha2::Digest as _;
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
            let bindings = crate::runs::trial::eligibility::tests::prepared_program_bindings(2);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let state = FakeContainerState::new(FakeScript::default());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let cancellation = CancelLatch::new();
            let mut publications = OraclePublications::create(
                &held,
                root.path(),
                trial(),
                &step().plan_digest,
                &bindings,
                &services,
                Some(&cancellation),
            )
            .unwrap();
            // Passive NoReward IO fixture, not an executed program or a grade.
            let mut record = no_reward();
            record.reference_solution = Some(ReferenceSolutionRecord::Terminated {
                termination: ToolTermination::Exited { code: 17 },
            });
            record.base_commit = Some("a".repeat(40));
            record.base_tree = Some("b".repeat(40));
            let bytes = b"original passive patch bytes\n".to_vec();
            record.patch = Some(FrozenPatch {
                sha256: format!("{:x}", sha2::Sha256::digest(&bytes)),
                bytes: bytes.clone(),
                base_tree: record.base_tree.clone().unwrap(),
            });
            record.verifier_output =
                Some((b"original stdout".to_vec(), b"original stderr".to_vec()));
            let capture = publications
                .freeze
                .freeze_step_artifacts(&step(), &record)
                .await
                .unwrap();
            publications
                .sink
                .publish_seal(StepSealRecord::new(
                    step(),
                    "step-0".into(),
                    capture,
                    publications.verifier(),
                ))
                .await
                .unwrap();
            let witness = publications
                .witness
                .publish_witness(&step(), &record)
                .await
                .unwrap();
            publications
                .sink
                .publish_closure(StepClosureRecord::new(
                    step(),
                    witness,
                    None,
                    StepClosure::Closed {},
                ))
                .await
                .unwrap();
            let original_witness =
                std::fs::read(root.path().join("verify-0/verification.json")).unwrap();
            let original_reference: crate::runs::trial::eligibility::oracle_record::OracleStepObservation =
                serde_json::from_slice(
                    &std::fs::read(root.path().join("step-0/reference.json")).unwrap(),
                )
                .unwrap();
            assert_eq!(original_reference.base_commit, record.base_commit);
            assert_eq!(original_reference.base_tree, record.base_tree);
            assert!(original_reference.fresh_replay.is_none());
            record
                .teardown_errors
                .push("original later cleanup error".into());
            record.secondary_stage_failures.push(StageFailure {
                stage: TrialStage::Teardown,
                reason: "original later stage failure".into(),
                admission: None,
            });
            let run = OracleRun::Program {
                result: Err(StepProgramError::Step {
                    step: Box::new(step()),
                    stage: TrialStage::Teardown,
                    reason: "passive returned failure fixture".into(),
                    record: Box::new(record.clone()),
                }),
                completed_prefix: Vec::new(),
            };
            let (_, count) = publications.publish_returned_observations(&run).unwrap();
            assert_eq!(count, 1);
            let returned: crate::runs::trial::eligibility::oracle_record::OracleStepObservation =
                serde_json::from_slice(
                    &std::fs::read(root.path().join("step-0/outcome.json")).unwrap(),
                )
                .unwrap();
            assert_eq!(returned.reference_solution, record.reference_solution);
            assert_eq!(returned.verification, record.verification);
            assert_eq!(returned.base_commit, original_reference.base_commit);
            assert_eq!(returned.base_tree, original_reference.base_tree);
            assert_eq!(returned.teardown_errors, record.teardown_errors);
            assert_eq!(
                returned.secondary_stage_failures,
                record.secondary_stage_failures
            );
            assert!(
                returned.has_patch_file
                    && returned.has_verifier_output
                    && returned.capture.is_some()
            );
            assert_eq!(
                std::fs::read(root.path().join("step-0/patch.diff")).unwrap(),
                bytes
            );
            assert_eq!(
                std::fs::read(root.path().join("verify-0/stdout.txt")).unwrap(),
                b"original stdout"
            );
            assert_eq!(
                std::fs::read(root.path().join("verify-0/verification.json")).unwrap(),
                original_witness
            );
            drop(publications);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn program_frozen_patch_without_replay_refuses_before_publication() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let held =
                aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
            let bindings = crate::runs::trial::eligibility::tests::prepared_program_bindings(2);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let state = FakeContainerState::new(FakeScript::default());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let cancellation = CancelLatch::new();
            let mut publications = OraclePublications::create(
                &held,
                root.path(),
                trial(),
                &step().plan_digest,
                &bindings,
                &services,
                Some(&cancellation),
            )
            .unwrap();
            // Deliberately incomplete passive input must not manufacture artifact-only
            // publication for a FrozenPatch program. This is not a graded execution.
            let mut record = no_reward();
            record.verification_authority =
                Some(crate::model::core::verification::VerificationAuthority::FrozenPatch);
            let before = std::fs::read(root.path().join("journal.jsonl")).unwrap();
            assert!(
                publications
                    .freeze
                    .freeze_step_artifacts(&step(), &record)
                    .await
                    .is_err()
            );
            assert!(publications.original.frozen.borrow()[0].is_none());
            assert!(!root.path().join("step-0/verification-input").exists());
            assert!(!root.path().join("step-0/patch.diff").exists());
            assert_eq!(
                std::fs::read(root.path().join("journal.jsonl")).unwrap(),
                before
            );
            publications.finish_journal(false).unwrap();
            drop(publications);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn originating_cancelled_freeze_never_caches_or_acknowledges_inputs() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let held =
                aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
            let bindings = crate::runs::trial::eligibility::tests::prepared_program_bindings(2);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let state = FakeContainerState::new(FakeScript::default());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let cancellation = CancelLatch::new();
            let mut publications = OraclePublications::create(
                &held,
                root.path(),
                trial(),
                &step().plan_digest,
                &bindings,
                &services,
                Some(&cancellation),
            )
            .unwrap();
            let record = no_reward();
            let captured = publications
                .freeze
                .freeze_step_artifacts(&step(), &record)
                .await
                .unwrap();
            assert_eq!(
                publications.original.frozen.borrow()[0],
                Some(captured.clone())
            );
            let second = StepKey {
                ordinal: 1,
                ..step()
            };
            let before = std::fs::read(root.path().join("journal.jsonl")).unwrap();
            assert!(cancellation.fire(CancelSource::Operator));
            assert!(
                publications
                    .freeze
                    .freeze_step_artifacts(&second, &record)
                    .await
                    .is_err()
            );
            assert!(publications.original.frozen.borrow()[1].is_none());
            assert!(!publications.original.has_patch_file.borrow()[1]);
            assert!(!root.path().join("step-1/verification-input").exists());
            // A completed earlier seal is DATA, not the cancelled step's ACK authority.
            let foreign = StepSealRecord::new(
                second.clone(),
                "step-1".into(),
                captured,
                publications.verifier(),
            );
            assert!(publications.sink.publish_seal(foreign).await.is_err());
            assert!(
                publications
                    .witness
                    .publish_witness(&second, &record)
                    .await
                    .is_err()
            );
            assert_eq!(
                std::fs::read(root.path().join("journal.jsonl")).unwrap(),
                before
            );
            drop(publications);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn oracle_ack_refuses_detached_journal_even_after_identical_entry_replacement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let held =
                aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
            let bindings = crate::runs::trial::eligibility::tests::prepared_program_bindings(2);
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let state = FakeContainerState::new(FakeScript::default());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let services = worker.services(&clock);
            let cancellation = CancelLatch::new();
            let mut publications = OraclePublications::create(
                &held,
                root.path(),
                trial(),
                &step().plan_digest,
                &bindings,
                &services,
                Some(&cancellation),
            )
            .unwrap();
            let captured = publications
                .freeze
                .freeze_step_artifacts(&step(), &no_reward())
                .await
                .unwrap();
            let seal =
                StepSealRecord::new(step(), "step-0".into(), captured, publications.verifier());
            let bytes = std::fs::read(root.path().join("journal.jsonl")).unwrap();
            std::fs::rename(
                root.path().join("journal.jsonl"),
                root.path().join("detached.jsonl"),
            )
            .unwrap();
            aiperf_core::fsio::artifact_file::write_create_new_at(&held, "journal.jsonl", &bytes)
                .unwrap();
            assert!(publications.sink.publish_seal(seal).await.is_err());
            assert!(publications.closed_witnesses().unwrap().is_empty());
            assert_eq!(
                std::fs::read(root.path().join("journal.jsonl")).unwrap(),
                bytes
            );
            assert_eq!(
                std::fs::read(root.path().join("detached.jsonl")).unwrap(),
                bytes
            );
            drop(publications);
            worker.close().await;
        })
        .await;
}
