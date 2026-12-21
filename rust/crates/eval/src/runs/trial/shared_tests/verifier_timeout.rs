// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verifier deadline evidence boundary proofs over the fake runtime: the
//! settled verifier's bounded redacted partial output persists as the verify
//! generation's `stdout.txt`/`stderr.txt`, and a reward file present at the
//! deadline is never read. The allowance runs on a virtual clock driven by the
//! test pump; nothing here waits on wall-clock sleeps.

use super::*;
use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
use aiperf_workloads::agent::api::environment::SecretValue;

/// Virtual verifier allowance; the pump fast-forwards straight to it.
const TIMEOUT_ALLOWANCE: Duration = Duration::from_secs(300);

/// Fast-forward the virtual allowance until the runtime settles the held
/// verifier command. Only this allowance timeline advances; transport and
/// reaper deadlines stay parked on a separate simulation clock.
async fn drive_allowance_to_settlement(
    sim: &aiperf_core::clock::SimClock,
    mechanism: &FakeMechanism,
) {
    for _ in 0..100_000 {
        tokio::task::yield_now().await;
        if let Some(at) = sim.next_event_time() {
            sim.advance_to(at);
        }
        if mechanism.stops() > 0 {
            return;
        }
    }
    panic!("the verifier allowance never settled the held command");
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_timeout_persists_redacted_partial_output_as_verify_artifacts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("verifier-timeout-artifacts").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "verifier-timeout-artifacts",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let sim_clock: Rc<dyn Clock> = sim.clone();
            let mut services = worker.services(&clock);
            services.allowance_clock = &sim_clock;
            let contexts = phase_contexts(runtime, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            runtime.activate_agent(None).unwrap();
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            runtime.quiesce_agent(&deadline).await.unwrap();
            runtime
                .retain_diagnostic_redactions(&[SecretValue::new("verifier-partial-secret")])
                .unwrap();
            for _ in 0..3 {
                mechanism.push_command(FakeCommand::default());
            }
            mechanism.push_command(FakeCommand {
                stdout: b"pytest collected 66 items\nverifier-partial-secret\nstill running"
                    .to_vec(),
                stderr: b"warning: slow verifier-partial-secret test".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let stage = VerifyStage::enter();
            let (outcome, ()) = tokio::join!(
                run_verifier(
                    &services,
                    &task,
                    &stage,
                    runtime,
                    &contexts,
                    PatchApply::InPlace,
                    TIMEOUT_ALLOWANCE,
                ),
                drive_allowance_to_settlement(&sim, &mechanism),
            );
            assert!(matches!(
                outcome.result,
                Err(VerifierError::NoReward(NoRewardCause::VerifierTimeout))
            ));
            let (expected_stdout, expected_stderr) = outcome
                .output
                .clone()
                .expect("the settled verifier's partial output is timeout evidence");
            let mut record = TrialRecord::failed(TrialStage::Verify, "evidence fixture");
            apply_verifier_outcome(&mut record, outcome);
            assert!(
                matches!(
                    record.verification,
                    VerifyRecord::NoReward {
                        cause: NoRewardCause::VerifierTimeout,
                        exit_status: None
                    }
                ),
                "the deadline stays an authored no-reward without a measured exit"
            );
            let persisted = tempfile::tempdir().unwrap();
            crate::runs::trial::harbor_run::write_harbor_trial_artifacts(
                persisted.path(),
                &record,
                crate::runs::trial::harbor_run::HarborArtifactLayout::VerificationGeneration,
            )
            .unwrap();
            let stdout = std::fs::read(persisted.path().join("stdout.txt")).unwrap();
            let stderr = std::fs::read(persisted.path().join("stderr.txt")).unwrap();
            assert_eq!(stdout, expected_stdout, "the persisted file is the record");
            assert_eq!(stderr, expected_stderr);
            for bytes in [&stdout, &stderr] {
                let text = String::from_utf8_lossy(bytes);
                assert!(
                    !text.contains("verifier-partial-secret"),
                    "diagnostic redaction covers persisted timeout evidence"
                );
                assert!(text.contains("[REDACTED]"));
            }
            assert!(String::from_utf8_lossy(&stdout).contains("still running"));
            let requests = mechanism.commands();
            assert_eq!(requests[3].argv, verifier_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_timeout_never_reads_a_late_reward() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("verifier-timeout-no-late-reward").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "verifier-timeout-no-late-reward",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let sim_clock: Rc<dyn Clock> = sim.clone();
            let mut services = worker.services(&clock);
            services.allowance_clock = &sim_clock;
            let contexts = phase_contexts(runtime, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            runtime.activate_agent(None).unwrap();
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            runtime.quiesce_agent(&deadline).await.unwrap();
            // A reward written at or after the deadline must never be read.
            mechanism.set_export_file("/logs/verifier/reward.txt".into(), b"1".to_vec());
            for _ in 0..3 {
                mechanism.push_command(FakeCommand::default());
            }
            mechanism.push_command(FakeCommand {
                stdout: b"interrupted mid-run".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let stage = VerifyStage::enter();
            let (outcome, ()) = tokio::join!(
                run_verifier(
                    &services,
                    &task,
                    &stage,
                    runtime,
                    &contexts,
                    PatchApply::InPlace,
                    TIMEOUT_ALLOWANCE,
                ),
                drive_allowance_to_settlement(&sim, &mechanism),
            );
            assert!(
                matches!(
                    outcome.result,
                    Err(VerifierError::NoReward(NoRewardCause::VerifierTimeout))
                ),
                "a reward file present at the deadline is never accepted"
            );
            assert_eq!(outcome.exit_status, None);
            assert!(outcome.output.is_some());
            let exports = mechanism.exports();
            assert!(
                exports.iter().all(|(root, paths)| {
                    root != "/logs/verifier"
                        || paths
                            .iter()
                            .all(|path| path != "reward.json" && path != "reward.txt")
                }),
                "a deadline never even requests the reward files: {exports:?}"
            );
            let requests = mechanism.commands();
            assert_eq!(requests[3].argv, verifier_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn verifier_timeout_evidence_stays_bounded() {
    use crate::execution::contracts::RetainedOutputStream;

    tokio::task::LocalSet::new()
        .run_until(async {
            let task = task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let mechanism = Rc::new(FakeMechanism::new());
            let factory = EvalTaskFactory::new(mechanism.clone());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let label = EnvLabel::new("verifier-timeout-bounded").unwrap();
            let spec = agent_environment_spec(&task, "fixture-image", "unrestricted", None);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "verifier-timeout-bounded",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .unwrap();
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(10),
                    )),
                )
                .await
                .unwrap();
            let runtime = &opened.task;
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let sim_clock: Rc<dyn Clock> = sim.clone();
            let mut services = worker.services(&clock);
            services.allowance_clock = &sim_clock;
            let contexts = phase_contexts(runtime, &task, &services, TaskRole::Agent)
                .await
                .unwrap();
            runtime.activate_agent(None).unwrap();
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            runtime.quiesce_agent(&deadline).await.unwrap();
            for _ in 0..3 {
                mechanism.push_command(FakeCommand::default());
            }
            // Overflow the retained head + tail: the omitted middle must not
            // surface in the persisted evidence, and no marker bytes are added.
            let mut flooded = vec![b'H'; RetainedOutputStream::HEAD_BYTES];
            flooded.extend(std::iter::repeat_n(b'M', 1024));
            flooded.extend(std::iter::repeat_n(b'T', RetainedOutputStream::TAIL_BYTES));
            mechanism.push_command(FakeCommand {
                stdout: flooded,
                is_held: true,
                ..Default::default()
            });
            let stage = VerifyStage::enter();
            let (outcome, ()) = tokio::join!(
                run_verifier(
                    &services,
                    &task,
                    &stage,
                    runtime,
                    &contexts,
                    PatchApply::InPlace,
                    TIMEOUT_ALLOWANCE,
                ),
                drive_allowance_to_settlement(&sim, &mechanism),
            );
            assert!(matches!(
                outcome.result,
                Err(VerifierError::NoReward(NoRewardCause::VerifierTimeout))
            ));
            let (stdout, _) = outcome.output.as_ref().expect("bounded partial output");
            let mut expected = vec![b'H'; RetainedOutputStream::HEAD_BYTES];
            expected.extend(std::iter::repeat_n(b'T', RetainedOutputStream::TAIL_BYTES));
            assert_eq!(
                *stdout, expected,
                "timeout evidence retains exactly the bounded head and tail"
            );
            assert!(!stdout.contains(&b'M'), "the omitted middle stays omitted");
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            worker.close().await;
        })
        .await;
}
