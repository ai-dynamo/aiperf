// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-input suite recovery/regrade journeys over the real framed fake provider.
//! Source controls only until Main executes them remotely; no model/provider parity claim.

use super::program_parent_cancellation::{prepared_program_tasks, program_source};
use super::*;
use crate::model::wire::step::result::{ProgramAggregate, StepVerificationWitness};
use crate::model::wire::task::runtime::TaskRole;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::record::VerifyRecord;
use aiperf_workloads::agent::blobs::{BlobResolver as _, FileBlobResolver};
use sha2::{Digest as _, Sha256};

struct ProgramFixture {
    _root: tempfile::TempDir,
    run: PathBuf,
    tasks: BTreeMap<String, BoundHarborTask>,
    plan: EvalRunPlanDocument,
    state: Arc<FakeContainerState>,
    key: TrialKey,
}

impl ProgramFixture {
    async fn new() -> Self {
        let root = super::scratch::tempdir();
        let source = program_source(&root);
        let manifest = std::fs::read_to_string(source.join("task.toml")).unwrap();
        // The real first grader expects 43; the second expects 42. Both read
        // the same genuinely collected 42, producing actual separate grades 0,1.
        let manifest = manifest.replace("name = 'one'\n", "name = 'one'\n[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ndocker_image = 'grader:zero'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n");
        std::fs::write(source.join("task.toml"), manifest).unwrap();
        let zero = root.path().join("zero-grader-image");
        std::fs::create_dir(&zero).unwrap();
        let mut image: Value =
            serde_json::from_slice(&std::fs::read(source.join("tests/fake-image.json")).unwrap())
                .unwrap();
        image["task"] = serde_json::json!("grader-zero");
        image["files"]["/tests/fake-expect.json"] =
            serde_json::json!("{\"/work/answer.txt\":\"43\"}");
        std::fs::write(
            zero.join("fake-image.json"),
            serde_json::to_vec(&image).unwrap(),
        )
        .unwrap();
        let mut wire = serde_json::to_value(config(
            &["networks"],
            &["p"],
            serde_json::json!({"concurrency":{"trials":1}, "retry":{"max_trials":2}}),
        ))
        .unwrap();
        wire["sandbox"]["verify"] = serde_json::json!("authored");
        let mut config: EvalRunConfig = serde_json::from_value(wire).unwrap();
        config.validate().unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let tasks = prepared_program_tasks(
            &source,
            &mut config,
            &state,
            &[
                (&zero, "grader:zero"),
                (&source.join("tests"), "grader:fixture"),
            ],
        )
        .await;
        let plan = plan_document(config, &tasks.values().collect::<Vec<_>>()).unwrap();
        let key = TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".to_owned(),
                task_id: "networks".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        Self {
            run: root.path().join("run"),
            _root: root,
            tasks,
            plan,
            state,
            key,
        }
    }

    fn services(&self, hooks: EvalRunHooks) -> EvalRunServices {
        services(
            &self.state,
            &sessions(&[("networks", "write /work/answer.txt 42")]),
            hooks,
            policy(),
        )
    }

    fn agent_executions(&self) -> Vec<crate::model::wire::task::runtime::TrialExecutionContext> {
        self.state
            .execution_identities()
            .into_iter()
            .filter_map(|(identity, role)| (role == TaskRole::Agent).then_some(identity))
            .collect()
    }

    fn parent(&self, journal: &str, key: &TrialKey) -> (PathBuf, Value, ProgramAggregate) {
        let rows = read_journal(&self.run.join(journal)).unwrap();
        let path = rows
            .iter()
            .rev()
            .find_map(|row| match &row.event {
                EvalJournalEvent::TrialFinished {
                    key: actual,
                    record,
                    ..
                } if actual == key => Some(self.run.join(record.as_str())),
                _ => None,
            })
            .unwrap();
        let document: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let aggregate: ProgramAggregate =
            serde_json::from_value(document["program"].clone()).unwrap();
        aggregate.validate().unwrap();
        let reference = serde_json::from_value(document["report"].clone()).unwrap();
        let sealed = FileBlobResolver::open(path.parent().unwrap())
            .unwrap()
            .resolve(&reference)
            .unwrap();
        let original: ProgramAggregate = serde_json::from_slice(&sealed).unwrap();
        assert_eq!(
            serde_json::to_value(&original).unwrap(),
            serde_json::to_value(&aggregate).unwrap()
        );
        for constituent in &aggregate.steps {
            let bytes = std::fs::read(self.run.join(constituent.record.as_str())).unwrap();
            assert_eq!(format!("{:x}", Sha256::digest(&bytes)), constituent.sha256);
            let witness: StepVerificationWitness = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(witness.step, constituent.step);
        }
        (path, document, aggregate)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn genuine_regrade_resumes_current_pass_closure_without_agent_or_previous_pass_fill() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            for no_reward in [false, true] {
                let fixture = ProgramFixture::new().await;
                run_eval_run(
                    &fixture.run,
                    fixture.plan.clone(),
                    fixture.tasks.clone(),
                    fixture.services(EvalRunHooks::default()),
                )
                .await
                .unwrap();
                let original_journal = std::fs::read(fixture.run.join("journal.jsonl")).unwrap();
                let (original_path, original, aggregate) = fixture.parent("journal.jsonl", &fixture.key);
                assert_eq!(aggregate.reward.unwrap().metrics.get("reward"), Some(&0.5));
                let original_record = std::fs::read(&original_path).unwrap();
                let final_verification: VerifyRecord =
                    serde_json::from_value(original["verification"].clone()).unwrap();
                assert!(
                    matches!(&final_verification, VerifyRecord::Verified { metrics, .. } if metrics.get("reward") == Some(&1.0))
                );
                let agents = fixture.agent_executions();
                // Reserve a real original generation before any effect, then leave its
                // unpublished entry intact. It grants no grade or resource settlement.
                {
                    let owner = RunDirLock::acquire(&fixture.run).unwrap();
                    let trial =
                        crate::runs::scheduler::trial_worker::TrialDirectory::open_from_owner(&owner, &fixture.key)
                            .unwrap();
                    let (generation, reserved) =
                        crate::runs::scheduler::trial_worker::VerifyDirectory::reserve(&trial, 3).unwrap();
                    assert_eq!(generation, 3);
                    aiperf_core::fsio::artifact_file::write_create_new_at(
                        reserved.custody(),
                        "interrupted.txt",
                        b"original reserved entry",
                    )
                    .unwrap();
                    reserved.custody().sync_all().unwrap();
                }
                let hooks = EvalRunHooks {
                    crash_after_record: Some(2),
                    ..Default::default()
                };
                assert!(matches!(
                    regrade_eval_run(&RunDirLock::acquire(&fixture.run).unwrap(),
                        fixture.tasks.clone(),
                        fixture.services(hooks)
                    )
                    .await,
                    Err(EvalRunError::InjectedCrash)
                ));
                let partial = read_journal(&fixture.run.join("journal.1.jsonl")).unwrap();
                assert!(
                    matches!(&partial.last().unwrap().event, EvalJournalEvent::StepClosed { closure } if closure.step.ordinal == 0 && closure.record.as_str().contains("/verify-4/"))
                );
                assert!(
                    !partial
                        .iter()
                        .any(|row| matches!(&row.event, EvalJournalEvent::TrialFinished { .. }))
                );
                let closed = partial.last().unwrap().clone();
                if no_reward {
                    // Only the still-uncovered second verifier can run. Fault both
                    // genuine fake task labels without changing capture/image pins.
                    for task in ["networks", "grader"] {
                        fixture.state.arm_fault(FakeFault {
                            task: task.to_owned(),
                            op: FakeOperation::VerifierNoReward,
                            times: 1,
                        });
                    }
                }
                regrade_eval_run(&RunDirLock::acquire(&fixture.run).unwrap(),
                    fixture.tasks.clone(),
                    fixture.services(EvalRunHooks::default()),
                )
                .await
                .unwrap();
                assert_eq!(fixture.agent_executions(), agents);
                assert_eq!(
                    std::fs::read(fixture.run.join("journal.jsonl")).unwrap(),
                    original_journal
                );
                assert_eq!(std::fs::read(original_path).unwrap(), original_record);
                let trial = fixture.run.join(fixture.key.directory().as_str());
                assert_eq!(
                    std::fs::read(trial.join("verify-3/interrupted.txt")).unwrap(),
                    b"original reserved entry"
                );
                let rows = read_journal(&fixture.run.join("journal.1.jsonl")).unwrap();
                assert_eq!(rows.iter().filter(|row| matches!(&row.event, EvalJournalEvent::StepClosed { closure } if closure.step.ordinal == 0)).count(), 1);
                assert_eq!(
                    rows.iter().find(|row| row.seq == closed.seq).unwrap().event,
                    closed.event
                );
                let (_, parent, aggregate) = fixture.parent("journal.1.jsonl", &fixture.key);
                let EvalJournalEvent::StepClosed {
                    closure: original_closure,
                } = &closed.event
                else {
                    panic!("unexpected test case")
                };
                assert_eq!(aggregate.steps[0].record, original_closure.record);
                if no_reward {
                    assert!(!aggregate.settled);
                    assert!(aggregate.reward.is_none());
                    assert_eq!(
                        aggregate.diagnostic_reward.unwrap().metrics.get("reward"),
                        Some(&0.0)
                    );
                    assert_eq!(aggregate.steps.len(), 1);
                    assert!(matches!(
                        serde_json::from_value::<VerifyRecord>(parent["verification"].clone()).unwrap(),
                        VerifyRecord::NoReward { .. }
                    ));
                } else {
                    assert!(aggregate.settled);
                    assert_eq!(aggregate.reward.unwrap().metrics.get("reward"), Some(&0.5));
                    assert_eq!(aggregate.steps.len(), 2);
                    assert!(aggregate.steps[1].record.as_str().contains("/verify-5/"));
                    assert_eq!(
                        serde_json::from_value::<VerifyRecord>(parent["verification"].clone()).unwrap(),
                        final_verification
                    );
                    regrade_eval_run(&RunDirLock::acquire(&fixture.run).unwrap(),
                        fixture.tasks.clone(),
                        fixture.services(EvalRunHooks::default()),
                    )
                    .await
                    .unwrap();
                    let (_, _, fresh) = fixture.parent("journal.2.jsonl", &fixture.key);
                    assert!(
                        fresh
                            .steps
                            .iter()
                            .all(|step| !aggregate.steps.iter().any(|old| old.record == step.record))
                    );
                    assert_eq!(fresh.reward.unwrap().metrics.get("reward"), Some(&0.5));
                    assert_eq!(fixture.agent_executions(), agents);
                }
                assert_eq!(fixture.state.live_containers(), 0);
            }
        }))
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn incomplete_original_program_resumes_as_unscored_then_retries_only_new_agent_identity() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            let fixture = ProgramFixture::new().await;
            // StepAgentRecorded now durably precedes StepSealed: sequence 3 is
            // the original step-0 seal after Opened, TrialStarted, and the
            // session record. Crash at that seal so resume exercises the
            // incomplete-original recovery path rather than a closed step.
            let hooks = EvalRunHooks {
                crash_after_record: Some(3),
                ..Default::default()
            };
            assert!(matches!(
                run_eval_run(
                    &fixture.run,
                    fixture.plan.clone(),
                    fixture.tasks.clone(),
                    fixture.services(hooks)
                )
                .await,
                Err(EvalRunError::InjectedCrash)
            ));
            let before = read_journal(&fixture.run.join("journal.jsonl")).unwrap();
            assert!(
                matches!(&before.last().unwrap().event, EvalJournalEvent::StepSealed { seal } if seal.step.ordinal == 0)
            );
            let original = fixture.run.join(fixture.key.directory().as_str());
            let frozen = std::fs::read(original.join("step-0/frozen-inputs.json")).unwrap();
            let prior_agents = fixture.agent_executions();
            resume_eval_run(&RunDirLock::acquire(&fixture.run).unwrap(),
                fixture.tasks.clone(),
                fixture.services(EvalRunHooks::default()),
            )
            .await
            .unwrap();
            assert_eq!(
                std::fs::read(original.join("step-0/frozen-inputs.json")).unwrap(),
                frozen
            );
            let rows = read_journal(&fixture.run.join("journal.jsonl")).unwrap();
            assert!(rows.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialRetry { key, verify_only:false, .. } if key == &fixture.key)));
            let (_, failed, aggregate) = fixture.parent("journal.jsonl", &fixture.key);
            assert!(!aggregate.settled);
            assert!(aggregate.reward.is_none());
            assert!(matches!(
                serde_json::from_value::<VerifyRecord>(failed["verification"].clone()).unwrap(),
                VerifyRecord::Verified { ref metrics, .. } if metrics.get("reward") == Some(&0.0)
            ));
            let mut next = fixture.key.clone();
            next.trial_index = 1;
            assert!(rows.iter().any(|row| matches!(&row.event, EvalJournalEvent::TrialStarted { key, verify_only:false } if key == &next)));
            let (_, _, retried) = fixture.parent("journal.jsonl", &next);
            assert_eq!(retried.reward.unwrap().metrics.get("reward"), Some(&0.5));
            let after = fixture.agent_executions();
            assert_eq!(
                after
                    .iter()
                    .filter(|identity| identity.trial == 0)
                    .count(),
                prior_agents.len()
            );
            assert!(after.iter().any(|identity| identity.trial == 1));
            assert_eq!(fixture.state.live_containers(), 0);
        }))
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_shared_binding_selects_fresh_recovery_only_from_protected_mode() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            use crate::model::core::verification::VerificationAuthority;
            let root = super::scratch::tempdir();
            let source = program_source(&root);
            let manifest = std::fs::read_to_string(source.join("task.toml")).unwrap();
            let separate = "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n";
            assert!(manifest.contains(separate));
            std::fs::write(source.join("task.toml"), manifest.replace(separate, "")).unwrap();
            let mut wire = serde_json::to_value(config(
                &["networks"],
                &["p"],
                serde_json::json!({"concurrency":{"trials":1}}),
            ))
            .unwrap();
            wire["sandbox"]["verify"] = serde_json::json!("fresh");
            let mut config: EvalRunConfig = serde_json::from_value(wire).unwrap();
            config.validate().unwrap();
            let state = FakeContainerState::new(FakeScript::default());
            let tasks = prepared_program_tasks(&source, &mut config, &state, &[]).await;
            let task = &tasks["networks"];
            assert!(
                task.prepared_program()
                    .unwrap()
                    .bindings()
                    .iter()
                    .all(|binding| binding.verifier.is_none())
            );
            for (mode, authority) in [
                (VerifyMode::Authored, VerificationAuthority::LiveEnvironment),
                (VerifyMode::InPlace, VerificationAuthority::LiveEnvironment),
                (VerifyMode::Fresh, VerificationAuthority::FrozenPatch),
            ] {
                let policy = crate::runs::scheduler::driver::ProgramRecoveryPolicy::from_task(task, mode)
                    .unwrap()
                    .unwrap();
                assert_eq!(policy.authorities, vec![authority; 2]);
            }
            assert_eq!(state.live_containers(), 0);
            assert!(state.execution_identities().is_empty());
        }))
        .await;
}

struct NoDispatchFactory;
impl crate::runs::scheduler::worker::EvalRunWorkerFactory for NoDispatchFactory {
    fn build(
        &self,
        _: usize,
    ) -> Result<Box<dyn crate::runs::scheduler::worker::EvalRunWorker>, String> {
        Err("quarantined original trial must not dispatch".to_owned())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn actual_program_quarantine_scopes_outnumber_retry_count_but_charge_one_trial() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            let fixture = ProgramFixture::new().await;
            run_eval_run(
                &fixture.run,
                fixture.plan.clone(),
                fixture.tasks.clone(),
                fixture.services(EvalRunHooks::default()),
            )
            .await
            .unwrap();
            regrade_eval_run(&RunDirLock::acquire(&fixture.run).unwrap(),
                fixture.tasks.clone(),
                fixture.services(EvalRunHooks::default()),
            )
            .await
            .unwrap();
            let original = read_journal(&fixture.run.join("journal.jsonl")).unwrap();
            let current = read_journal(&fixture.run.join("journal.1.jsonl")).unwrap();
            let history = vec![original];
            let mut replay = crate::runs::scheduler::driver::Replay::default();
            replay.absorb_history(&history[0]);
            replay.apply(&current);
            let (order, _) = crate::runs::scheduler::trial_keys(&fixture.plan).unwrap();
            let programs = crate::runs::scheduler::program_recovery_policies(
                &fixture.tasks,
                fixture.plan.config.sandbox.as_ref().unwrap().verify,
            )
            .unwrap();
            let actual: Vec<_> = fixture
                .state
                .execution_identities()
                .into_iter()
                .filter_map(|(identity, role)| {
                    (role == TaskRole::Verifier && identity.generation > 2).then_some(identity)
                })
                .collect();
            assert_eq!(actual.len(), 2);
            assert!(
                actual
                    .iter()
                    .all(|identity| identity.generation > replay.verify_starts[&fixture.key])
            );
            let source =
                super::task_runtime::reported_quarantine_source(fixture.state.clone(), actual.clone());
            let owner = RunDirLock::acquire(&fixture.run).unwrap();
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = crate::runs::scheduler::frozen_clock::FrozenClock::new();
            source
                .initialize_run(&owner.directory, &fixture.run, &clock)
                .await
                .unwrap();
            let provider = ProviderSelection::Task(source);
            let pending = crate::runs::scheduler::quarantined_execution_keys(
                &provider,
                &order,
                &replay,
                &history,
                &current,
                Some(&owner),
                &programs,
            )
            .unwrap();
            assert_eq!(pending, BTreeSet::from([fixture.key.clone()]));
            for bad in [
                crate::model::wire::task::runtime::TrialExecutionContext { task: "foreign".to_owned(),
                ..actual[0].clone() },
                crate::model::wire::task::runtime::TrialExecutionContext { generation: 999,
                ..actual[0].clone() },
            ] {
                let source =
                    super::task_runtime::reported_quarantine_source(fixture.state.clone(), vec![bad]);
                assert!(
                    crate::runs::scheduler::quarantined_execution_keys(
                        &ProviderSelection::Task(source),
                        &order,
                        &replay,
                        &history,
                        &current,
                        Some(&owner),
                        &programs
                    )
                    .is_err()
                );
            }
            // A genuine resource journal plus matching source seal is still not an
            // ordinal admission: this generation preceded the real closure frontier.
            let path = fixture
                .run
                .join(fixture.key.directory().as_str())
                .join("verify-3/started.json");
            let bytes = std::fs::read(&path).unwrap();
            let mut changed: Value = serde_json::from_slice(&bytes).unwrap();
            let later = &replay.steps[&fixture.key].sealed[&1];
            changed["step"] = serde_json::to_value(&later.step).unwrap();
            changed["original_seal"] = serde_json::to_value(later).unwrap();
            std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            assert!(
                crate::runs::scheduler::quarantined_execution_keys(
                    &provider,
                    &order,
                    &replay,
                    &history,
                    &current,
                    Some(&owner),
                    &programs
                )
                .is_err()
            );
            std::fs::write(&path, bytes).unwrap();
            let missing_frontier: Vec<_> = current
                .iter()
                .filter(|row| !matches!(&row.event, EvalJournalEvent::StepClosed { .. }))
                .cloned()
                .collect();
            assert!(
                crate::runs::scheduler::quarantined_execution_keys(
                    &provider,
                    &order,
                    &replay,
                    &history,
                    &missing_frontier,
                    Some(&owner),
                    &programs
                )
                .is_err()
            );
            // Exercise the original scheduler, with precisely one slot/envelope. Two
            // valid unresolved scopes must charge once and remain pending, never clean.
            let digest = fixture.plan.digest().unwrap();
            let journal = crate::runs::journal::EvalJournal::create(
                &fixture.run.join("journal.2.jsonl"),
                clock.clone(),
                crate::runs::scheduler::opened(&fixture.plan, &digest, 2),
            )
            .unwrap();
            let mut journal = crate::runs::scheduler::progress::ObservedJournal::new(journal, None);
            let initial = read_journal(&fixture.run.join("journal.2.jsonl")).unwrap();
            replay.apply(&initial);
            let resources = crate::runs::scheduler::trial_resources(&fixture.tasks["networks"]);
            let limits =
                crate::runs::scheduler::capacity::ResourceLimits::new(1, resources.cpu_millis, resources.memory_bytes)
                    .unwrap();
            let resources = BTreeMap::from([("networks".to_owned(), resources)]);
            let breaker =
                aiperf_workloads::agent::admission::AdmissionBreaker::new(clock, policy(), Vec::new()).unwrap();
            let hooks = EvalRunHooks::default();
            let admission = crate::runs::scheduler::driver::Admission {
                run_dir: &fixture.run,
                owner: Some(&owner),
                order: &order,
                max_attempts: 2,
                verify: crate::model::wire::policy::VerifyMode::Authored,
                limits,
                resources: &resources,
                programs: &programs,
                quarantined: &pending,
                profile_permits: BTreeMap::from([("p".to_owned(), 1)]),
                breaker: &breaker,
                live: None,
                hooks: &hooks,
                is_full_retry_allowed: false,
            };
            let queue = crate::runs::scheduler::driver::initial_work(&admission, &mut replay, &mut journal).unwrap();
            assert!(queue.is_empty());
            let mut pool = crate::runs::scheduler::worker::WorkerPool::spawn(0, Arc::new(NoDispatchFactory)).unwrap();
            let result = crate::runs::scheduler::driver::drive(&admission, &mut replay, &mut journal, &mut pool, queue)
                .await
                .unwrap();
            assert!(
                matches!(result, crate::runs::scheduler::driver::DriveOutcome::CleanupPending(keys) if keys == pending)
            );
            assert_eq!(
                read_journal(&fixture.run.join("journal.2.jsonl"))
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(fixture.state.live_containers(), 0);
        }))
        .await;
}

#[cfg(target_os = "linux")]
#[path = "program_recovery/fresh.rs"]
mod fresh;
