// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held-entry source controls, not real quiescence or provider qualification.

use super::*;
use crate::model::wire::step::result::StepVerificationWitness;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::scheduler::step_program::{EvalRunStepPublisher, StepDirectory};

fn step() -> StepKey {
    StepKey {
        attempt: TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "t".into(),
                repetition_index: 0,
            },
            trial_index: 0,
        },
        plan_digest: "a".repeat(64),
        ordinal: 0,
    }
}

fn observation(step: StepKey) -> QuiescedCaptureObservation {
    QuiescedCaptureObservation {
        schema: "aiperf.eval.quiesced-capture-observation/2".into(),
        step,
        observer_ordinal: 0,
        original_task_id: "fixture-task".into(),
        original_task_generation: "fixture-generation".into(),
        agent_outcome_observed: false,
        ordinary_agent_failure: None,
        request_attribution: "unestablished".into(),
    }
}

#[test]
fn witness_binds_original_held_observation_after_directory_label_replacement() {
    use sha2::{Digest as _, Sha256};
    let root = tempfile::tempdir().unwrap();
    let step = step();
    std::fs::create_dir_all(root.path().join(step.attempt.directory().as_str())).unwrap();
    let run = aiperf_core::fsio::artifact_file::open_run_directory(root.path()).unwrap();
    let trial = crate::runs::scheduler::trial_worker::TrialDirectory::hold_for_test(
        &step.attempt,
        root.path(),
        &run,
    );
    let directories = vec![StepDirectory::create(&trial, 0).unwrap()];
    directories[0]
        .publish_quiesced_capture(observation(step.clone()))
        .unwrap();
    let original = trial.path().join("held-step");
    std::fs::rename(&directories[0].path, &original).unwrap();
    std::fs::create_dir(&directories[0].path).unwrap();
    let publisher = EvalRunStepPublisher::new(&trial, &step.plan_digest, &directories);
    let record = crate::runs::trial::TrialRecord::failed(
        crate::model::wire::trial::stage::TrialStage::Verify,
        "fixture",
    );
    let reference = publisher.publish_witness(&step, &record).unwrap();
    let witness: StepVerificationWitness =
        serde_json::from_slice(&std::fs::read(root.path().join(reference.as_str())).unwrap())
            .unwrap();
    let capture = witness.capture.unwrap();
    let bytes = std::fs::read(original.join("capture-quiesced.json")).unwrap();
    assert_eq!(capture.sha256, format!("{:x}", Sha256::digest(bytes)));
    assert_eq!(
        capture.record.as_str(),
        format!(
            "{}/step-0/capture-quiesced.json",
            step.attempt.directory().as_str()
        )
    );
    assert!(!directories[0].path.join("capture-quiesced.json").exists());
    let mut foreign = step;
    foreign.ordinal = 1;
    assert!(directories[0].capture_reference(&foreign).is_err());
}

#[test]
fn replaced_or_mutated_observation_cannot_be_bound_as_original() {
    for replace in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let step = step();
        std::fs::create_dir_all(root.path().join(step.attempt.directory().as_str())).unwrap();
        let run = aiperf_core::fsio::artifact_file::open_run_directory(root.path()).unwrap();
        let trial = crate::runs::scheduler::trial_worker::TrialDirectory::hold_for_test(
            &step.attempt,
            root.path(),
            &run,
        );
        let directory = StepDirectory::create(&trial, 0).unwrap();
        assert!(directory.capture_reference(&step).unwrap().is_none());
        directory
            .publish_quiesced_capture(observation(step.clone()))
            .unwrap();
        let path = directory.path.join("capture-quiesced.json");
        let mut bytes = std::fs::read(&path).unwrap();
        if replace {
            std::fs::rename(&path, root.path().join("original.json")).unwrap();
            aiperf_core::fsio::artifact_file::write_create_new_at(
                &directory.custody,
                "capture-quiesced.json",
                &bytes,
            )
            .unwrap();
        } else {
            bytes[0] ^= 1;
            std::fs::write(&path, bytes).unwrap();
        }
        assert!(directory.capture_reference(&step).is_err());
    }
}
