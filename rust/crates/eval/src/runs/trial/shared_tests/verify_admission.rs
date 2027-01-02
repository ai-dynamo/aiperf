// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original held verification custody and cancellation admission controls.

use super::*;
use sha2::{Digest as _, Sha256};

#[tokio::test(flavor = "current_thread")]
async fn cancelled_failed_patch_application_is_ungraded_with_original_diagnostics() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in ["uncancelled", "cancelled", "cancelled-cleanup-error"] {
                let task = task(true);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let svc = worker.services(&clock);
                let OracleRun::Ran { record, .. } =
                    run_oracle_attempt(&task, plan(VerifyMode::Fresh), &svc, None, None).await
                else {
                    panic!("original Oracle did not run")
                };
                let original_verifies = state
                    .log()
                    .iter()
                    .filter(|entry| entry.starts_with("verify:"))
                    .count();
                let mut patch = record.patch.clone().unwrap();
                // Explicit negative input, not a claimed pristine captured seal: the
                // existing fake apply parser really rejects these non-applicable bytes.
                patch.bytes = b"not-an-applicable-patch".to_vec();
                patch.sha256 = format!("{:x}", Sha256::digest(&patch.bytes));
                let (applied, release) = state.pause_next_harness_result(
                    "networks",
                    vec![
                        "/bin/sh".into(),
                        "-c".into(),
                        apply_script(&patch.base_tree, Some(VERIFY_PATCH_PATH)),
                    ],
                );
                if mode == "cancelled-cleanup-error" {
                    state.arm_fault(FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::DeleteRefused,
                        times: 1,
                    });
                }
                let cancellation = CancelLatch::new();
                let verify = run_verify_only(
                    &task,
                    &svc,
                    record.image_id.as_deref().unwrap(),
                    PhaseNetwork::NoNetwork,
                    Some(&cancellation),
                    VerifyOnlyInputs {
                        fresh_replay: None,
                        custody_root: None,
                        patch: Some(patch),
                        artifacts: Vec::new(),
                        expected_verifier_image_id: None,
                    },
                );
                let cancel = async {
                    applied
                        .await
                        .expect("actual Harness apply result milestone");
                    if mode != "uncancelled" {
                        cancellation.fire(CancelSource::Operator);
                    }
                    release.send(()).unwrap();
                };
                let (result, ()) = tokio::join!(verify, cancel);
                assert_eq!(
                    state
                        .log()
                        .iter()
                        .filter(|entry| entry.starts_with("verify:"))
                        .count(),
                    original_verifies
                );
                assert!(result.agent.is_none());
                if mode == "uncancelled" {
                    assert!(matches!(
                        result.verification,
                        VerifyRecord::PatchApplyFailed {}
                    ));
                    assert_eq!(result.reward(), Some(0.0));
                } else {
                    assert!(matches!(result.verification, VerifyRecord::NotRun {}));
                    assert!(result.reward().is_none());
                    assert_eq!(result.secondary_stage_failures.len(), 1);
                    assert_eq!(result.secondary_stage_failures[0].stage, TrialStage::Verify);
                    assert!(
                        result.secondary_stage_failures[0]
                            .reason
                            .contains("patch application failed")
                    );
                }
                assert_eq!(
                    result.teardown_errors.is_empty(),
                    mode != "cancelled-cleanup-error"
                );
                worker.close().await;
                // Refused exact cleanup is accounted, not retried with broader
                // authority or silently swept by the fake worker.
                let refused = mode == "cancelled-cleanup-error";
                assert_eq!(state.live_containers(), usize::from(refused));
                assert_eq!(worker.leaked_environments(), u64::from(refused));
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn queued_shared_verification_retains_original_cancellation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(true);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let mut svc = worker.services(&clock);
            let selected = plan(VerifyMode::Authored);
            let mut opened = provision_stage(
                &task,
                selected,
                StepVerificationSelection::Enabled,
                &svc,
                None,
                ProvisionPurpose::ReferenceSolution,
                None,
            )
            .await
            .unwrap();
            let key = VerifyStage::enter();
            let termination = reference_solution::run_solution(
                &svc,
                &mut opened,
                task.private.solution(&key).unwrap(),
                None,
            )
            .await
            .unwrap();
            assert_eq!(termination, Some(ToolTermination::Exited { code: 0 }));
            let AgentStage::Frozen(frozen) = freeze_stage(&task, &svc, opened, None, None).await
            else {
                panic!("original reference state did not freeze")
            };
            let cancellation = CancelLatch::new();
            let permits = tokio::sync::Semaphore::new(0);
            svc.verifiers = Some(&permits);
            let mut verification =
                Box::pin(frozen.verify_shared_step(&task, &svc, Some(&cancellation)));
            std::future::poll_fn(|cx| {
                use std::{future::Future, task::Poll};
                match verification.as_mut().poll(cx) {
                    Poll::Pending => Poll::Ready(()),
                    Poll::Ready(_) => panic!("Shared verifier was not queued on its actual permit"),
                }
            })
            .await;
            cancellation.fire(CancelSource::Operator);
            permits.add_permits(1);
            let record = match verification.await {
                Err(record) => record,
                Ok(_) => panic!("cancelled Shared verifier was graded"),
            };
            assert!(matches!(record.verification, VerifyRecord::NotRun {}));
            assert!(record.reward().is_none());
            assert!(record.agent.is_none());
            assert!(record.teardown_errors.is_empty());
            assert_eq!(
                state
                    .log()
                    .iter()
                    .filter(|entry| entry.starts_with("agent:"))
                    .count(),
                1
            );
            assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
            assert_eq!(state.live_containers(), 0);
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn verify_only_preserves_original_held_directory_and_cancel_fences_admission() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in ["held-replaced", "cancel-before", "cancel-permit"] {
                let task = task(true);
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut svc = worker.services(&clock);
                let OracleRun::Ran { record, solve } =
                    run_oracle_attempt(&task, plan(VerifyMode::Fresh), &svc, None, None).await
                else {
                    panic!("oracle omitted")
                };
                assert_eq!(solve, Some(ToolTermination::Exited { code: 0 }));
                assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                let agent_count = state
                    .log()
                    .iter()
                    .filter(|s| s.starts_with("agent:"))
                    .count();
                let before = state.log();
                let original_creates = before
                    .iter()
                    .filter(|entry| entry.starts_with("create:"))
                    .count();
                let original_verifies = before
                    .iter()
                    .filter(|entry| entry.starts_with("verify:"))
                    .count();
                let root = tempfile::tempdir().unwrap();
                let label = root.path().join("reserved-pass");
                let moved = root.path().join("held-original");
                std::fs::create_dir(&label).unwrap();
                let directory =
                    aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
                std::fs::rename(&label, &moved).unwrap();
                std::fs::create_dir(&label).unwrap();
                std::fs::write(label.join("foreign"), b"untouched").unwrap();
                let execution = crate::model::wire::task::runtime::TrialExecutionContext {
                    profile: "profile".into(),
                    task: "networks".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 1,
                };
                svc.execution = Some(&execution);
                svc.custody_directory = Some(label.clone());
                let cancellation = CancelLatch::new();
                let permits = tokio::sync::Semaphore::new(0);
                if mode == "cancel-before" {
                    cancellation.fire(CancelSource::Operator);
                }
                if mode == "cancel-permit" {
                    svc.verifiers = Some(&permits);
                }
                let mut retry = Box::pin(run_verify_only(
                    &task,
                    &svc,
                    record.image_id.as_deref().unwrap(),
                    PhaseNetwork::NoNetwork,
                    Some(&cancellation),
                    VerifyOnlyInputs {
                        fresh_replay: None,
                        custody_root: Some(&directory),
                        patch: record.patch,
                        artifacts: Vec::new(),
                        expected_verifier_image_id: None,
                    },
                ));
                if mode == "cancel-permit" {
                    // This fake's image revalidation is ready and docker_ops is absent;
                    // the first pending boundary is the actual zero-permit semaphore.
                    std::future::poll_fn(|cx| {
                        use std::{future::Future, task::Poll};
                        match retry.as_mut().poll(cx) {
                            Poll::Pending => Poll::Ready(()),
                            Poll::Ready(_) => panic!("verifier permit did not fence admission"),
                        }
                    })
                    .await;
                    cancellation.fire(CancelSource::Operator);
                    permits.add_permits(1);
                }
                let retried = retry.await;
                let after = state.log();
                if mode == "held-replaced" {
                    assert_eq!(retried.reward(), Some(1.0), "{:?}", retried.verification);
                    assert!(
                        moved
                            .join("custody/gen-1/verifier/task-custody.jsonl")
                            .is_file()
                    );
                    assert_eq!(
                        after
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        original_creates + 1
                    );
                    assert_eq!(
                        after
                            .iter()
                            .filter(|entry| entry.starts_with("verify:"))
                            .count(),
                        original_verifies + 1
                    );
                } else {
                    assert!(matches!(retried.verification, VerifyRecord::NotRun {}));
                    assert!(retried.reward().is_none());
                    assert!(retried.agent.is_none());
                    assert!(retried.agent_failure.is_none());
                    assert!(retried.teardown_errors.is_empty());
                    assert!(!moved.join("custody").exists());
                    assert_eq!(
                        after
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        original_creates
                    );
                    assert_eq!(
                        after
                            .iter()
                            .filter(|entry| entry.starts_with("verify:"))
                            .count(),
                        original_verifies
                    );
                }
                assert!(!label.join("custody").exists());
                assert_eq!(std::fs::read(label.join("foreign")).unwrap(), b"untouched");
                assert_eq!(
                    agent_count,
                    state
                        .log()
                        .iter()
                        .filter(|s| s.starts_with("agent:"))
                        .count()
                );
                worker.close().await;
                assert_eq!(state.live_containers(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn implicit_singleton_retains_outer_cancellation_and_real_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(true);
            for mode in [
                "cancel-before",
                "cancel-staging",
                "cancel-solve",
                "cancel-staging-cleanup-error",
            ] {
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let svc = worker.services(&clock);
                let cancellation = CancelLatch::new();
                if mode == "cancel-before" {
                    cancellation.fire(CancelSource::Operator);
                }
                let started = (mode == "cancel-solve").then(|| state.block_next_agent("networks"));
                let staged = mode.starts_with("cancel-staging").then(|| {
                    state.pause_next_harness_result(
                        "networks",
                        vec![
                            "/bin/sh".into(),
                            "-c".into(),
                            format!(
                                "chmod -R a+rX {0} && chmod a+x {0}/solve.sh",
                                ORACLE_SOLUTION_DIR
                            ),
                        ],
                    )
                });
                if mode == "cancel-staging-cleanup-error" {
                    state.arm_fault(FakeFault {
                        task: "networks".into(),
                        op: FakeOperation::DeleteRefused,
                        times: 1,
                    });
                }
                let execution = run_oracle_attempt(
                    &task,
                    plan(VerifyMode::Fresh),
                    &svc,
                    Some(&cancellation),
                    None,
                );
                let cancel = async {
                    if let Some(started) = started {
                        // The real helper waits for an actual Stop after protected Started/stdin.
                        started.await.unwrap();
                        cancellation.fire(CancelSource::Operator);
                    }
                    if let Some((staged, release)) = staged {
                        staged.await.expect("actual preactivation chmod result");
                        cancellation.fire(CancelSource::Operator);
                        release.send(()).unwrap();
                    }
                };
                let (run, ()) = tokio::join!(execution, cancel);
                let OracleRun::Ran { record, solve } = run else {
                    panic!("implicit singleton was replaced")
                };
                assert_eq!(
                    solve,
                    (mode == "cancel-solve").then_some(ToolTermination::Interrupted),
                    "{mode}"
                );
                assert!(
                    matches!(record.verification, VerifyRecord::NotRun {}),
                    "{mode}: {:?}",
                    record.verification
                );
                assert!(record.reward().is_none());
                assert!(record.agent.is_none());
                assert!(record.agent_failure.is_none());
                assert!(record.reference_solution.is_none());
                assert_eq!(
                    record.teardown_errors.is_empty(),
                    mode != "cancel-staging-cleanup-error"
                );
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                if mode != "cancel-staging-cleanup-error" {
                    assert_eq!(state.live_containers(), 0);
                }
                worker.close().await;
                // An authority refusal needs explicit exact-generation recovery;
                // draining the original reaper cannot assert resource absence.
                let refused = mode == "cancel-staging-cleanup-error";
                assert_eq!(state.live_containers(), usize::from(refused));
                assert_eq!(worker.leaked_environments(), u64::from(refused));
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn implicit_singleton_fresh_permit_preserves_outer_latch_and_uncancelled_bytes() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(true);
            let mut ordinary = None;
            for mode in ["no-latch", "unfired", "cancelled"] {
                let state = FakeContainerState::new(FakeScript::default());
                let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let mut svc = worker.services(&clock);
                let cancellation = CancelLatch::new();
                let permits = tokio::sync::Semaphore::new(0);
                svc.verifiers = Some(&permits);
                let mut execution = Box::pin(run_oracle_attempt(
                    &task,
                    plan(VerifyMode::Fresh),
                    &svc,
                    (mode != "no-latch").then_some(&cancellation),
                    None,
                ));
                std::future::poll_fn(|cx| {
                    use std::{future::Future, task::Poll};
                    match execution.as_mut().poll(cx) {
                        Poll::Ready(_) => {
                            panic!("original singleton bypassed the closed verifier permit")
                        }
                        Poll::Pending
                            if state.log().iter().any(|entry| entry == "delete:networks") =>
                        {
                            Poll::Ready(())
                        }
                        Poll::Pending => Poll::Pending,
                    }
                })
                .await;
                // The genuine solution and freeze completed, and the original Agent
                // was deleted. Fresh admission is held by the real zero-permit gate.
                assert_eq!(state.live_containers(), 0);
                assert!(state.log().iter().any(|entry| entry == "freeze:networks"));
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                assert_eq!(permits.available_permits(), 0);
                if mode == "cancelled" {
                    cancellation.fire(CancelSource::Operator);
                }
                permits.add_permits(1);
                let OracleRun::Ran { record, solve } = execution.await else {
                    panic!("implicit singleton was replaced")
                };
                assert_eq!(solve, Some(ToolTermination::Exited { code: 0 }));
                assert!(record.patch.is_some());
                assert!(record.agent.is_none());
                assert!(record.agent_failure.is_none());
                assert!(record.reference_solution.is_none());
                assert!(record.teardown_errors.is_empty());
                assert_eq!(
                    state
                        .log()
                        .iter()
                        .filter(|entry| entry.starts_with("agent:"))
                        .count(),
                    1
                );
                if mode == "cancelled" {
                    assert!(matches!(record.verification, VerifyRecord::NotRun {}));
                    assert!(record.reward().is_none());
                    assert!(!state.log().iter().any(|entry| entry.starts_with("verify:")));
                    assert_eq!(
                        state
                            .log()
                            .iter()
                            .filter(|entry| entry.starts_with("create:"))
                            .count(),
                        1
                    );
                } else {
                    assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                    let sandbox = SandboxConfig {
                        extra_docker_compose: Vec::new(),
                        force_build: false,
                        verify: VerifyMode::Fresh,
                        verifier_egress: VerifierEgress::None,
                        image_ledger: None,
                        image: None,
                        workdir: None,
                        backend: Default::default(),
                        kubernetes: None,
                        source_cache: None,
                        offline_images: None,
                    };
                    let fields = harbor_trial_fields(
                        &sandbox,
                        plan(VerifyMode::Fresh).networks,
                        &record,
                        worker.leaked_environments(),
                    )
                    .unwrap();
                    let directory = tempfile::tempdir().unwrap();
                    let annotations = crate::runs::trial::harbor_run::write_harbor_trial_artifacts(
                        directory.path(),
                        &record,
                        crate::runs::trial::harbor_run::HarborArtifactLayout::Trial,
                    )
                    .unwrap();
                    let evidence = ["patch.diff", "verifier/stdout.txt", "verifier/stderr.txt"]
                        .map(|path| std::fs::read(directory.path().join(path)).unwrap());
                    let wire =
                        serde_json::to_vec(&(fields, annotations, evidence, &solve)).unwrap();
                    if mode == "no-latch" {
                        ordinary = Some(wire);
                    } else {
                        assert_eq!(
                            wire,
                            *ordinary.as_ref().unwrap(),
                            "unfired outer latch changed singleton bytes"
                        );
                    }
                }
                assert_eq!(state.live_containers(), 0);
                worker.close().await;
            }
        })
        .await;
}
