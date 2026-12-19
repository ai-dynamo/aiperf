// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine framed/Git-backed Fresh Suite recovery journeys; source controls, not execution proof.

use super::*;
use crate::model::core::verification::VerificationAuthority;
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
use crate::model::wire::fresh_replay::{DESCRIPTOR_PATH, FreshReplayDescriptor, SNAPSHOT_PATH};
use sha2::Sha256;
use std::io::Read as _;

const FRESH_SETUP_FIXTURE: &str = "count=0\nif [ -f /work/setup-count ]; then count=$(cat /work/setup-count); fi\nprintf '%s' \"$((count + 1))\" > /work/setup-count\n";
const FRESH_GRADER_WRITE: &str = "printf '%s' grader > /work/grader-only";

impl ProgramFixture {
    async fn fresh() -> Self {
        assert!(
            std::path::Path::new("/usr/bin/git").is_file(),
            "genuine Fresh fixture requires native Git"
        );
        let root = super::super::scratch::tempdir();
        let source = program_source(&root);
        let manifest = std::fs::read_to_string(source.join("task.toml")).unwrap();
        let separate = "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n";
        assert!(manifest.contains(separate));
        let manifest = manifest
            .replace(separate, "")
            .replace("artifacts = ['/work/answer.txt']", "artifacts = ['/work']");
        std::fs::write(source.join("task.toml"), manifest).unwrap();
        std::fs::create_dir_all(source.join("steps/one/workdir")).unwrap();
        std::fs::write(
            source.join("steps/one/workdir/setup.sh"),
            FRESH_SETUP_FIXTURE,
        )
        .unwrap();
        std::fs::write(
            source.join("tests/test.sh"),
            format!("{FRESH_GRADER_WRITE}\nexit 0\n"),
        )
        .unwrap();
        std::fs::write(
            source.join("tests/fake-expect.json"),
            r#"{"/work/answer.txt":"42","/work/setup-count":"1","/work/grader-only":"grader"}"#,
        )
        .unwrap();
        let mut wire = serde_json::to_value(config(
            &["networks"],
            &["p"],
            serde_json::json!({"concurrency":{"trials":1}, "retry":{"max_trials":2}}),
        ))
        .unwrap();
        wire["sandbox"]["verify"] = serde_json::json!("fresh");
        let mut config: EvalRunConfig = serde_json::from_value(wire).unwrap();
        config.validate().unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let tasks = prepared_program_tasks(&source, &mut config, &state, &[]).await;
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
}

fn file_identity(path: &std::path::Path) -> ArtifactCaptureFileIdentity {
    let mut file = std::fs::File::open(path).unwrap();
    let mut hash = Sha256::new();
    let mut length = 0;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).unwrap();
        if count == 0 {
            break;
        }
        length += u64::try_from(count).unwrap();
        hash.update(&buffer[..count]);
    }
    ArtifactCaptureFileIdentity {
        length,
        sha256: hash.finalize().into(),
    }
}

fn original_fresh_seal(fixture: &ProgramFixture, ordinal: u32) -> Value {
    let rows = read_journal(&fixture.run.join("journal.jsonl")).unwrap();
    let seal = rows
        .iter()
        .find_map(|row| match &row.event {
            EvalJournalEvent::StepSealed { seal }
                if seal.step.attempt == fixture.key && seal.step.ordinal == ordinal =>
            {
                Some(seal)
            }
            _ => None,
        })
        .unwrap();
    serde_json::to_value(&seal.fresh_replay).unwrap()
}

impl ProgramFixture {
    fn original_fresh_inputs(&self, graders: usize) -> Vec<(PathBuf, ArtifactCaptureFileIdentity)> {
        let policy = crate::runs::scheduler::program_recovery_policies(
            &self.tasks,
            self.plan.config.sandbox.as_ref().unwrap().verify,
        )
        .unwrap();
        assert_eq!(
            policy["networks"].authorities,
            vec![VerificationAuthority::FrozenPatch; 2]
        );
        let rows = read_journal(&self.run.join("journal.jsonl")).unwrap();
        let seals = rows
            .iter()
            .filter_map(|row| match &row.event {
                EvalJournalEvent::StepSealed { seal } if seal.step.attempt == self.key => {
                    Some(seal)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(seals.len(), 2);
        let bindings = self.tasks["networks"]
            .prepared_program()
            .unwrap()
            .bindings();
        let mut retained = Vec::new();
        let mut trees = Vec::new();
        for (ordinal, seal) in seals.iter().enumerate() {
            assert_eq!(seal.step.ordinal, u32::try_from(ordinal).unwrap());
            assert!(policy["networks"].admits_independent(seal));
            let path = self
                .run
                .join(self.key.directory().as_str())
                .join(format!("step-{ordinal}"));
            let frozen: Value =
                serde_json::from_slice(&std::fs::read(path.join("frozen-inputs.json")).unwrap())
                    .unwrap();
            assert_eq!(frozen["schema"], "aiperf.eval.frozen-step-inputs/2");
            assert_eq!(
                frozen["fresh_replay"],
                serde_json::to_value(&seal.fresh_replay).unwrap()
            );
            assert_eq!(frozen["inputs"]["verification_authority"], "frozen_patch");
            let replay = seal.fresh_replay.as_ref().unwrap();
            assert_eq!(
                file_identity(&path.join(DESCRIPTOR_PATH)),
                replay.descriptor
            );
            let descriptor: FreshReplayDescriptor =
                serde_json::from_slice(&std::fs::read(path.join(DESCRIPTOR_PATH)).unwrap())
                    .unwrap();
            let source = &bindings[ordinal].manifest;
            let expected_source = crate::model::wire::agent_stage::AgentStageTask {
                name: source.name.clone(),
                ordinal: source.ordinal,
                source_digest: source.source_digest.as_str().to_owned(),
                normalized_package_digest: source.normalized_package_digest.as_str().to_owned(),
                harbor_sha256: source.harbor_sha256.clone(),
                lock_sha256: source.lock_sha256.clone(),
                selection_sha256: source.selection_sha256.clone(),
            };
            assert_eq!(descriptor.source, expected_source);
            assert_eq!(descriptor.step, seal.step);
            assert_eq!(
                descriptor.image_id,
                frozen["inputs"]["image_id"].as_str().unwrap()
            );
            assert_eq!(
                descriptor.effective_workdir,
                frozen["inputs"]["effective_workdir"].as_str().unwrap()
            );
            assert_eq!(
                descriptor.base_commit,
                frozen["inputs"]["base_commit"].as_str().unwrap()
            );
            assert_eq!(
                descriptor.base_tree,
                frozen["inputs"]["base_tree"].as_str().unwrap()
            );
            assert_eq!(descriptor.patch, file_identity(&path.join("patch.diff")));
            assert_eq!(
                descriptor.baseline,
                file_identity(&path.join(SNAPSHOT_PATH))
            );
            if ordinal == 0 {
                assert!(descriptor.patch.length > 0);
            } else {
                assert_eq!(
                    descriptor.patch.length, 0,
                    "D2 is empty over inherited 42/setup state"
                );
            }
            trees.push(descriptor.base_tree);
            let held = aiperf_core::fsio::artifact_file::open_run_directory(&path).unwrap();
            let artifacts =
                crate::runs::trial::reload_raw_artifacts_at(&held, &seal.input_seal).unwrap();
            // Keep conventional captures in the original ordered declaration join.
            let _has_unrecorded_provenance = crate::runs::trial::validate_captured_declarations(
                &artifacts,
                bindings[ordinal].inputs.declared_artifacts(),
            )
            .unwrap();
            let mut work = artifacts.iter().filter(|artifact| {
                artifact.declaration.service() == "main" && artifact.declaration.source() == "/work"
            });
            let directory = work.next().expect("original main work capture is present");
            assert!(work.next().is_none(), "main work capture must be unique");
            assert_eq!(directory.declaration.source(), "/work");
            // This records authored-field presence, not runtime service liveness.
            assert!(directory.declaration.service_presence().is_some());
            assert!(directory.declaration.exclude().is_empty());
            assert_eq!(
                directory.collection_kind,
                Some(crate::runs::trial::ArtifactKind::Directory)
            );
            let crate::runs::trial::ArtifactOutcome::Collected { payload } = &directory.outcome
            else {
                panic!("original work tree must have a complete successful capture");
            };
            assert!(payload.is_directory());
            let mut members = BTreeMap::new();
            for index in 0..payload.len() {
                let member_path = payload.path(index).unwrap();
                let member = payload.member(index).unwrap();
                assert!(members.insert(member_path, (index, member)).is_none());
            }
            assert_eq!(members.len(), payload.len());
            assert_eq!(
                members.get(std::path::Path::new("")).unwrap().1.kind,
                crate::model::wire::task::protocol::MemberKind::Dir,
            );
            for (name, expected) in [("answer.txt", &b"42"[..]), ("setup-count", &b"1"[..])] {
                let (index, member) = members.get(std::path::Path::new(name)).unwrap();
                assert_eq!(
                    member.kind,
                    crate::model::wire::task::protocol::MemberKind::File
                );
                assert_eq!(member.length, u64::try_from(expected.len()).unwrap());
                let mut bytes = Vec::new();
                payload
                    .member_reader(*index)
                    .unwrap()
                    .read_to_end(&mut bytes)
                    .unwrap();
                assert_eq!(bytes.as_slice(), expected);
            }
            assert!(
                members
                    .keys()
                    .all(|member| !member.starts_with("grader-only")),
                "independent grader must not mutate original Agent's complete work inventory",
            );
            for leaf in [
                "frozen-inputs.json",
                "patch.diff",
                DESCRIPTOR_PATH,
                SNAPSHOT_PATH,
            ] {
                let path = path.join(leaf);
                retained.push((path.clone(), file_identity(&path)));
            }
        }
        assert_ne!(trees[0], trees[1]);
        let log = self.state.log();
        assert_eq!(
            log.iter()
                .filter(|entry| *entry == "step-setup:networks")
                .count(),
            1
        );
        let captures = log
            .iter()
            .filter_map(|entry| {
                entry
                    .strip_prefix("fresh-baseline-captured:networks:")
                    .and_then(|value| value.strip_suffix(":/work"))
            })
            .collect::<Vec<_>>();
        assert_eq!(captures.len(), 2);
        assert_eq!(
            captures[0], captures[1],
            "both windows belong to the same original Agent"
        );
        let restored = log
            .iter()
            .filter_map(|entry| entry.strip_prefix("fresh-baseline-restored:networks:"))
            .collect::<BTreeSet<_>>();
        assert_eq!(restored.len(), graders);
        assert!(!restored.contains(captures[0]));
        let executions = self.state.execution_identities();
        let original_verifiers = executions
            .iter()
            .filter(|(_, role)| *role == TaskRole::Verifier)
            .collect::<Vec<_>>();
        assert_eq!(original_verifiers.len(), graders);
        assert!(
            original_verifiers
                .iter()
                .all(|(execution, _)| execution.generation == 0),
            "original steps share logical parent pass0, not invented per-step generations"
        );
        assert_eq!(self.agent_executions().len(), 1);
        retained
    }
}

#[tokio::test(flavor = "current_thread")]
async fn genuine_fresh_final_close_cancel_never_opens_last_grader_or_publishes_parent() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            let fixture = ProgramFixture::fresh().await;
            let hooks = EvalRunHooks {
                cancel_final_program_publication: Some(fixture.key.clone()),
                ..Default::default()
            };
            let result = run_eval_run(
                &fixture.run,
                fixture.plan.clone(),
                fixture.tasks.clone(),
                fixture.services(hooks),
            )
            .await;
            assert!(result.is_err());
            let rows = read_journal(&fixture.run.join("journal.jsonl")).unwrap();
            assert!(
                !rows
                    .iter()
                    .any(|row| matches!(&row.event, EvalJournalEvent::TrialFinished { .. }))
            );
            assert_eq!(
                rows.iter()
                    .filter(|row| matches!(&row.event, EvalJournalEvent::StepClosed { .. }))
                    .count(),
                2
            );
            let trial = fixture.run.join(fixture.key.directory().as_str());
            assert!(!trial.join("verify-2/verification.json").exists());
            let settled: Value = serde_json::from_slice(
                &std::fs::read(trial.join("step-1/settlement.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                serde_json::from_value::<VerifyRecord>(settled["verification"].clone()).unwrap(),
                VerifyRecord::NotRun {}
            );
            let original_closed: VerifyRecord = serde_json::from_slice(
                &std::fs::read(trial.join("step-1/test-final-agent-closed.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(original_closed, VerifyRecord::NotRun {});
            let _ = fixture.original_fresh_inputs(1);
            assert_eq!(fixture.state.live_containers(), 0);
        }))
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn genuine_fresh_regrade_resumes_current_pass_from_original_inputs_without_agent_or_old_fill()
{
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            for no_reward in [false, true] {
                let fixture = ProgramFixture::fresh().await;
                run_eval_run(
                    &fixture.run,
                    fixture.plan.clone(),
                    fixture.tasks.clone(),
                    fixture.services(EvalRunHooks::default()),
                )
                .await
                .unwrap();
                let retained = fixture.original_fresh_inputs(2);
                let original_journal = std::fs::read(fixture.run.join("journal.jsonl")).unwrap();
                let (original_path, original, aggregate) = fixture.parent("journal.jsonl", &fixture.key);
                assert_eq!(aggregate.reward.unwrap().metrics.get("reward"), Some(&1.0));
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
                    // Only the still-uncovered second verifier can run. Fault its
                    // genuine task without changing original capture/image pins.
                    fixture.state.arm_fault(FakeFault {
                        task: "networks".to_owned(),
                        op: FakeOperation::VerifierNoReward,
                        times: 1,
                    });
                }
                regrade_eval_run(&RunDirLock::acquire(&fixture.run).unwrap(),
                    fixture.tasks.clone(),
                    fixture.services(EvalRunHooks::default()),
                )
                .await
                .unwrap();
                assert_eq!(fixture.agent_executions(), agents);
                for (path, original) in &retained {
                    assert_eq!(
                        &file_identity(path),
                        original,
                        "original Fresh inputs must not be rewritten"
                    );
                }
                let new_verifiers = fixture
                    .state
                    .execution_identities()
                    .into_iter()
                    .filter_map(|(execution, role)| {
                        (role == TaskRole::Verifier && execution.generation > 2)
                            .then_some(execution.generation)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(new_verifiers, vec![4, 5]);
                for (ordinal, generation) in [(0, 4), (1, 5)] {
                    let path = fixture
                        .run
                        .join(fixture.key.directory().as_str())
                        .join(format!("verify-{generation}/started.json"));
                    let start: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                    assert_eq!(start["kind"], "independent_original_inputs");
                    assert_eq!(start["step"]["ordinal"], ordinal);
                    assert_eq!(
                        start["original_seal"]["fresh_replay"],
                        original_fresh_seal(&fixture, ordinal)
                    );
                }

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
                        Some(&1.0)
                    );
                    assert_eq!(aggregate.steps.len(), 1);
                    assert!(matches!(
                        serde_json::from_value::<VerifyRecord>(parent["verification"].clone()).unwrap(),
                        VerifyRecord::NoReward { .. }
                    ));
                } else {
                    assert!(aggregate.settled);
                    assert_eq!(aggregate.reward.unwrap().metrics.get("reward"), Some(&1.0));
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
                    assert_eq!(fresh.reward.unwrap().metrics.get("reward"), Some(&1.0));
                    assert_eq!(fixture.agent_executions(), agents);
                }
                assert_eq!(fixture.state.live_containers(), 0);
            }
        }))
        .await;
}
