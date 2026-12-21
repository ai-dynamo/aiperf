// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual original-writer terminal accounting facts, not provider cleanup proof.
//! A recorded release never substitutes for actual actor finality or cleanup.

use super::*;
use crate::model::wire::task::resource_custody::TaskResourceCustodyTerminalObservation as Terminal;

fn fixture() -> (
    tempfile::TempDir,
    File,
    TrialExecutionContext,
    OwnedTaskIdentity,
) {
    let root = tempfile::tempdir().unwrap();
    let directory = File::open(root.path()).unwrap();
    let execution = TrialExecutionContext {
        profile: "model".into(),
        task: "task".into(),
        repetition_index: 0,
        trial: 0,
        generation: 1,
    };
    let mut identity = OwnedTaskIdentity {
        task_id: "original-task".into(),
        backend: "docker-cli".into(),
        site: "original-site".into(),
        resource: "original-resource".into(),
        generation: "original-generation".into(),
        container_generation: None,
        container: "main".into(),
        image: "original-image".into(),
    };
    identity.generation.clear();
    (root, directory, execution, identity)
}

fn original_recorder() -> (
    tempfile::TempDir,
    File,
    TrialExecutionContext,
    OwnedTaskIdentity,
    TaskResourceCustodyRecorder,
) {
    let (root, directory, execution, identity) = fixture();
    let recorder =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .unwrap();
    (root, directory, execution, identity, recorder)
}

#[test]
fn original_no_intent_prefix_is_read_only_and_not_actor_finality() {
    let (root, directory, execution, identity, recorder) = original_recorder();
    let before = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
    let prefix = recorder
        .terminal_preparation_prefix(&identity, None)
        .unwrap();
    assert_eq!(prefix.records, 1);
    assert!(matches!(
        recorder
            .snapshot()
            .unwrap()
            .history
            .terminal_observation(&identity),
        Ok(Terminal::NoCreateIntent)
    ));
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, Some(0)),
        Err(TaskRuntimeError::Identity)
    );
    assert!(!recorder.is_faulted());
    assert!(
        TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
            .is_err()
    );
    assert_eq!(
        std::fs::read(root.path().join("task-custody.jsonl")).unwrap(),
        before
    );
    recorder.register_admission(&identity, false).unwrap();
    assert_eq!(
        recorder
            .terminal_preparation_prefix(&identity, None)
            .unwrap(),
        prefix
    );
    // The observation grants no no-future-create authority: the original actor
    // can still begin its admitted call after this same read-only prefix query.
    assert_eq!(recorder.begin_create(&identity, false).unwrap(), 0);
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, None),
        Err(TaskRuntimeError::Uncertain)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, Some(0)),
        Err(TaskRuntimeError::Uncertain)
    );
    assert!(!recorder.is_faulted());
}

#[test]
fn not_created_requires_exact_original_ordinal_and_still_allows_actual_retry() {
    let (_root, _directory, _execution, identity, recorder) = original_recorder();
    recorder.register_admission(&identity, false).unwrap();
    let first = recorder.begin_create(&identity, false).unwrap();
    recorder
        .create_not_started(first, &identity.task_id)
        .unwrap();
    let prefix = recorder
        .terminal_preparation_prefix(&identity, Some(first))
        .unwrap();
    assert_eq!(prefix.records, 3);
    assert!(
        matches!(recorder.snapshot().unwrap().history.terminal_observation(&identity), Ok(Terminal::NotCreated { ordinal: 0, identity: observed }) if observed == &identity)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, None),
        Err(TaskRuntimeError::Identity)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, Some(1)),
        Err(TaskRuntimeError::Identity)
    );
    assert!(!recorder.is_faulted());
    let second = recorder.begin_create(&identity, false).unwrap();
    assert_eq!(second, 1);
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, Some(first)),
        Err(TaskRuntimeError::Uncertain)
    );
    recorder.create_refused(second, &identity.task_id).unwrap();
    assert_eq!(
        recorder
            .terminal_preparation_prefix(&identity, Some(second))
            .unwrap()
            .records,
        5
    );
    // A definite refusal can be retried by the still-live original actor.
    assert_eq!(recorder.begin_create(&identity, false).unwrap(), 2);
    assert!(!recorder.is_faulted());
}

#[test]
fn exact_latest_release_requires_all_predecessors_and_preserves_recreate_identity() {
    let (root, _directory, _execution, mut original, recorder) = original_recorder();
    recorder.register_admission(&original, false).unwrap();
    let ordinal = recorder.begin_create(&original, false).unwrap();
    let admitted = original.clone();
    original.generation = "generation-a".into();
    recorder.observed(ordinal, &original).unwrap();
    let mut current = original.clone();
    current.generation = "generation-b".into();
    current.image = "accepted-recreated-image".into();
    recorder
        .recreated(
            ordinal,
            &crate::model::wire::task::runtime::RecreateTransition {
                previous_identity: original.clone(),
                previous_image_id: "old-image".into(),
                observed_image_id: current.image.clone(),
                previous_generation_retired: true,
                previous_generation_absent: false,
                previous_started_at: "t1".into(),
                observed_started_at: "t2".into(),
                previous_restart_count: 0,
                observed_restart_count: 0,
            },
            &current,
            42,
        )
        .unwrap();
    assert_eq!(
        recorder.terminal_preparation_prefix(&current, Some(ordinal)),
        Err(TaskRuntimeError::Uncertain)
    );
    recorder.delete_requested(ordinal, &current).unwrap();
    assert_eq!(
        recorder.terminal_preparation_prefix(&current, Some(ordinal)),
        Err(TaskRuntimeError::Uncertain)
    );
    recorder.released(ordinal, &original).unwrap();
    assert_eq!(
        recorder.terminal_preparation_prefix(&current, Some(ordinal)),
        Err(TaskRuntimeError::Uncertain)
    );
    recorder.released(ordinal, &current).unwrap();
    let before = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
    let prefix = recorder
        .terminal_preparation_prefix(&current, Some(ordinal))
        .unwrap();
    assert_eq!(prefix.records, 7);
    assert!(
        matches!(recorder.snapshot().unwrap().history.terminal_observation(&current), Ok(Terminal::Released { ordinal: 0, identity }) if identity == &current)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&admitted, Some(ordinal)),
        Err(TaskRuntimeError::Identity)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&original, Some(ordinal)),
        Err(TaskRuntimeError::Identity)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&current, Some(ordinal + 1)),
        Err(TaskRuntimeError::Identity)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&current, None),
        Err(TaskRuntimeError::Identity)
    );
    assert!(!recorder.is_faulted());
    assert_eq!(
        std::fs::read(root.path().join("task-custody.jsonl")).unwrap(),
        before
    );
}

#[test]
fn changed_admission_is_not_a_no_intent_match_or_new_integrity_fault() {
    let (_root, _directory, _execution, identity, recorder) = original_recorder();
    recorder.register_admission(&identity, false).unwrap();
    for change in 0..3 {
        let mut foreign = identity.clone();
        match change {
            0 => foreign.site = "different-site".into(),
            1 => foreign.resource = "different-resource".into(),
            2 => foreign.image = "different-image".into(),
            _ => unreachable!(),
        }
        assert_eq!(
            recorder.terminal_preparation_prefix(&foreign, None),
            Err(TaskRuntimeError::Identity)
        );
        assert!(!recorder.is_faulted());
    }
    assert_eq!(
        recorder
            .terminal_preparation_prefix(&identity, None)
            .unwrap()
            .records,
        1
    );
}

#[test]
fn named_replacement_or_changed_prefix_sticky_fences_terminal_observations() {
    for replacement in [false, true] {
        let (root, directory, _execution, identity, recorder) = original_recorder();
        let named = root.path().join("task-custody.jsonl");
        let original = std::fs::read(&named).unwrap();
        if replacement {
            std::fs::rename(&named, root.path().join("retained-custody.jsonl")).unwrap();
            aiperf_core::fsio::artifact_file::write_create_new_at(
                &directory,
                "task-custody.jsonl",
                &original,
            )
            .unwrap();
        } else {
            let changed = String::from_utf8(original).unwrap().replacen(
                "\"profile\":\"model\"",
                "\"profile\":\"other\"",
                1,
            );
            std::fs::write(&named, changed).unwrap();
        }
        assert_eq!(
            recorder.terminal_preparation_prefix(&identity, None),
            Err(TaskRuntimeError::Uncertain)
        );
        assert!(recorder.is_faulted());
        assert!(
            recorder
                .terminal_preparation_prefix(&identity, None)
                .is_err()
        );
    }
}

#[test]
fn original_append_fault_cannot_be_downgraded_to_unrecorded_no_intent() {
    let (root, _directory, _execution, mut identity, recorder) = original_recorder();
    recorder.register_admission(&identity, false).unwrap();
    let ordinal = recorder.begin_create(&identity, false).unwrap();
    let named = root.path().join("task-custody.jsonl");
    std::fs::rename(named, root.path().join("retained-custody.jsonl")).unwrap();
    identity.generation = "observed-after-fault".into();
    assert_eq!(
        recorder.observed(ordinal, &identity),
        Err(TaskRuntimeError::Uncertain)
    );
    assert!(recorder.is_faulted());
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, Some(ordinal)),
        Err(TaskRuntimeError::Uncertain)
    );
    assert_eq!(
        recorder.terminal_preparation_prefix(&identity, None),
        Err(TaskRuntimeError::Uncertain)
    );
}
