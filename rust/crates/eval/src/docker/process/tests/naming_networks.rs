// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn l2_proof_names_are_opt_in_and_keep_exact_attempt_identity() {
    use super::l2_proof_resource_name;

    for revision in [None, Some("")] {
        for is_image in [false, true] {
            assert!(l2_proof_resource_name("digest", 41, 7, revision, is_image).is_none());
        }
    }
    assert_eq!(
        l2_proof_resource_name("digest", 41, 7, Some("2aeb922a3"), true).as_deref(),
        Some("aiperf-l2-digest-41-7:local-2aeb922a3")
    );
    assert_eq!(
        l2_proof_resource_name("digest", 41, 7, Some("2aeb922a3"), false).as_deref(),
        Some("aiperf-l2-digest-41-7")
    );
}

#[test]
fn docker_run_names_include_process_and_run_identity() {
    let first = docker_trial_suffix("blake3:identical-task").unwrap();
    let second = docker_trial_suffix("blake3:identical-task").unwrap();
    assert_ne!(
        first, second,
        "a new process cannot reuse a prior trial image tag"
    );
    assert!(first.starts_with("blake3identicaltask-"));
    assert_eq!(first.len(), "blake3identicaltask-".len() + 32);
    // The digest coordinate only annotates the name; its uniqueness is an
    // independent OS-random incarnation, so trial cleanup by name can never
    // match another process's or host's resources.
    for suffix in [&first, &second] {
        let incarnation = suffix.strip_prefix("blake3identicaltask-").unwrap();
        assert!(
            incarnation
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
            "{suffix:?}"
        );
    }
    assert_eq!(
        docker_image_name("digest", 41, 7),
        "aiperf-eval:digest-41-7"
    );
    assert_eq!(
        docker_container_name("digest", 42, 7),
        "aiperf-eval-digest-42-7"
    );
    assert_ne!(
        docker_container_name("digest", 41, 7),
        docker_container_name("digest", 42, 7)
    );
}

#[test]
fn absent_container_diagnostic_is_idempotent_cleanup() {
    assert!(reports_absent_resource(
        b"Error response from daemon: No such container: exact-id\n",
        "exact-id",
        false
    ));
    assert!(!reports_absent_resource(
        b"Error response from daemon: No such container: another-id\n",
        "exact-id",
        false
    ));
}

#[test]
fn late_create_cleanup_settles_immediate_absence_or_removal_without_full_deadline() {
    for initially_removed in [false, true] {
        let mut wait = ScriptedWait::new();
        let clock = wait.clock();
        let trials = Cell::new(0);
        let result = compensate_late_create_with(
            clock.clone(),
            "verifier-container",
            Duration::from_secs(10),
            |_: Duration| {
                trials.set(trials.get() + 1);
                Ok(if initially_removed && trials.get() == 1 {
                    DockerRemoveStatus::Removed
                } else {
                    DockerRemoveStatus::Absent
                })
            },
            &mut wait,
        );

        assert_eq!(result, Ok(()));
        assert_eq!(trials.get(), 12);
        assert_eq!(wait.log, vec![Duration::from_millis(10); 11]);
        assert_eq!(clock.now_ns(), Duration::from_millis(110).as_nanos() as i64);
    }
}

#[test]
fn late_create_cleanup_removes_a_create_that_materializes_during_settlement() {
    let mut wait = ScriptedWait::new();
    let clock = wait.clock();
    let materializes_at_ns = Duration::from_millis(90).as_nanos() as i64;
    let was_removed = Cell::new(false);

    let result = compensate_late_create_with(
        clock.clone(),
        "verifier-container",
        Duration::from_secs(10),
        |_: Duration| {
            if !was_removed.get() && clock.now_ns() >= materializes_at_ns {
                was_removed.set(true);
                Ok(DockerRemoveStatus::Removed)
            } else {
                Ok(DockerRemoveStatus::Absent)
            }
        },
        &mut wait,
    );

    assert_eq!(result, Ok(()));
    assert!(was_removed.get());
    // Removed at 90 ms restarts the 100 ms quiet window; two settled absences
    // at 190 ms and 200 ms conclude the name is free.
    assert_eq!(wait.log, vec![Duration::from_millis(10); 20]);
    assert_eq!(clock.now_ns(), Duration::from_millis(200).as_nanos() as i64);
}
