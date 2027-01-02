// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual prepared execution must retain its observed pins; early failures need not invent them.

use crate::runs::prepared_oracle_program as prepared;

fn passive_description() -> (
    crate::execution::task::timing::program::ReferenceProgramStepBinding,
    crate::runs::trial::eligibility::EligibilityKey,
    crate::runs::trial::eligibility::oracle_record::OracleStepObservation,
) {
    let task = crate::execution::task::harbor::BoundHarborTask::from_prepared_bindings(
        crate::runs::trial::eligibility::tests::prepared_program_bindings(2),
    )
    .unwrap();
    let sandbox = serde_json::from_value(serde_json::json!({
        "verify":"fresh", "verifier_egress":"none"
    }))
    .unwrap();
    let key =
        crate::runs::trial::eligibility::EligibilityKey::for_tasks(&sandbox, None, None, &[&task])
            .unwrap();
    let plan = task
        .imported()
        .unwrap()
        .package
        .live_execution_plan()
        .unwrap();
    let binding =
        crate::execution::task::timing::program::ReferenceProgramStepBinding::from_binding(
            0,
            0,
            key.task_timing.as_ref().unwrap()[0].clone(),
            &task.prepared_program().unwrap().bindings()[0],
            &plan.steps()[0],
            plan.multi_step_reward_strategy().unwrap(),
            &crate::execution::task::timing::program::execution_plan_sha256(&plan),
        );
    assert_eq!(
        binding.verifier_mode,
        crate::model::wire::verifier::VerifierMode::Separate
    );
    let step = crate::model::wire::step::identity::StepKey {
        attempt: super::trial(task.manifest.ordinal),
        plan_digest: binding.plan_sha256.clone(),
        ordinal: 0,
    };
    // Passive description predicates only, not fabricated execution or grades.
    let record = crate::runs::trial::TrialRecord::failed(
        crate::model::wire::trial::stage::TrialStage::Provision,
        "unobserved fixture",
    );
    let observation =
        crate::runs::trial::eligibility::oracle_record::OracleStepObservation::from_record(
            step, &record,
        )
        .unwrap();
    (binding, key, observation)
}

#[test]
fn independent_fresh_posture_refuses_artifact_only_grade_descriptions() {
    let (mut binding, key, mut observation) = passive_description();
    // Shared-mode Fresh grades require replay seals; Separate grades do not.
    binding.verifier_mode = crate::model::wire::verifier::VerifierMode::Shared;
    assert!(super::check_fresh_replay(None, &binding, &key, &observation, None).is_ok());
    for verification in [
        crate::model::wire::trial::record::VerifyRecord::Verified {
            metrics: std::collections::BTreeMap::new(),
            exit_status: 0,
            apply: crate::model::wire::trial::record::PatchApply::Empty,
            reward_digest: "passive".into(),
            is_reward_json: true,
        },
        crate::model::wire::trial::record::VerifyRecord::NoReward {
            cause: crate::model::wire::trial::record::NoRewardCause::RewardAbsent,
            exit_status: Some(0),
        },
        crate::model::wire::trial::record::VerifyRecord::PatchApplyFailed {},
        crate::model::wire::trial::record::VerifyRecord::PatchTooLarge { bytes: 1 },
    ] {
        observation.verification = verification;
        let error =
            super::check_fresh_replay(None, &binding, &key, &observation, None).unwrap_err();
        assert!(error.to_string().contains("lack their replay seal"));
    }
    observation.verification = crate::model::wire::trial::record::VerifyRecord::NotRun {};
    assert!(super::check_fresh_replay(None, &binding, &key, &observation, None).is_ok());
    binding.verifier_mode = crate::model::wire::verifier::VerifierMode::Separate;
    observation.verification = crate::model::wire::trial::record::VerifyRecord::NoReward {
        cause: crate::model::wire::trial::record::NoRewardCause::RewardAbsent,
        exit_status: Some(0),
    };
    assert!(super::check_fresh_replay(None, &binding, &key, &observation, None).is_ok());
}

#[test]
fn descriptor_budget_prefers_expected_scope_and_bounds_provisional_lengths_only() {
    use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
    use crate::model::wire::fresh_replay::{FreshReplayDescriptor, GitObjectFormat};
    use crate::runs::trial::fresh_replay::observe_fresh_replay_descriptor;

    struct Unreadable;
    impl std::io::Read for Unreadable {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("oversized descriptor must refuse before parsing");
        }
    }
    // Allocation-policy DATA only: no original-window, snapshot or grade claim.
    let (mut binding, key, mut observation) = passive_description();
    let image = format!("sha256:{}", "a".repeat(64));
    binding.image = crate::execution::task::timing::program::ReferenceImageBinding::Prepared {
        image_id: image.clone(),
        entry_sha256: "b".repeat(64),
        uv_is_proven: false,
        emulation: None,
    };
    binding.workdir = Some("/work".into());
    let large_scope = format!("/{}", "界\"".repeat(4096));
    observation.image_id = Some(image.clone());
    observation.effective_workdir = Some(large_scope.clone());
    let pinned =
        super::replay_descriptor_limit(&binding, &key, &observation.step, &observation).unwrap();
    let identity = ArtifactCaptureFileIdentity {
        length: 0,
        sha256: [0; 32],
    };
    let descriptor = FreshReplayDescriptor::new(
        observation.step.clone(),
        super::original_source(&binding, &key),
        image,
        large_scope.clone(),
        GitObjectFormat::Sha1,
        "c".repeat(40),
        "d".repeat(40),
        identity.clone(),
        identity,
    );
    let bytes = serde_json::to_vec(&descriptor).unwrap();
    assert!(observe_fresh_replay_descriptor(Unreadable, bytes.len() as u64, pinned).is_err());

    binding.image = crate::execution::task::timing::program::ReferenceImageBinding::Build {};
    binding.workdir = None;
    let provisional =
        super::replay_descriptor_limit(&binding, &key, &observation.step, &observation).unwrap();
    let observed =
        observe_fresh_replay_descriptor(bytes.as_slice(), bytes.len() as u64, provisional).unwrap();
    assert_eq!(observed.identity().length, bytes.len() as u64);
    assert_eq!(observed.descriptor().effective_workdir, large_scope);
    // Successful observation is deliberately NOT acceptance: the normal reader
    // still requires its immutable source/scope/Di/Bi/full-seal late join.
}

#[tokio::test(flavor = "current_thread")]
async fn genuine_prepared_grades_refuse_coordinated_missing_observations_on_cache_read() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for separate in [false, true] {
                let fixture = prepared::prepared(separate).await;
                let sandbox = serde_json::from_value(
                    serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
                )
                .unwrap();
                let key = crate::runs::trial::eligibility::EligibilityKey::for_tasks(
                    &sandbox,
                    None,
                    None,
                    &[&fixture.task],
                )
                .unwrap();
                let output = crate::runs::trial::eligibility::scratch::tempdir();
                let document = crate::runs::trial::eligibility::eligibility_command(
                    &sandbox,
                    key.clone(),
                    &[fixture.task],
                    &output.path().join("eligibility.json"),
                    &fixture.provider,
                    None,
                )
                .await
                .unwrap();
                assert_eq!(document.counts.eligible, 1);
                assert_eq!(
                    fixture
                        .state
                        .log()
                        .iter()
                        .filter(|line| line.starts_with("verify:"))
                        .count(),
                    2
                );
                assert_eq!(fixture.state.live_containers(), 0);
                for field in [
                    "image_id",
                    "image_emulation",
                    "effective_workdir",
                    "selected_verifier_image_id",
                ] {
                    if field == "selected_verifier_image_id" && !separate {
                        continue;
                    }
                    let copied = crate::runs::trial::eligibility::scratch::tempdir();
                    let path = copied.path().join("eligibility.json");
                    crate::runs::trial::eligibility::write_document(&path, &document).unwrap();
                    assert!(
                        crate::runs::trial::eligibility::read_existing(&path, &key)
                            .unwrap()
                            .is_some()
                    );
                    prepared::omit_observation(copied.path(), field);
                    let error = crate::runs::trial::eligibility::read_existing(&path, &key).unwrap_err();
                    match error {
                        crate::runs::trial::eligibility::EligibilityError::Invalid { reason, .. } => assert_eq!(
                            reason,
                            "original program evidence is unavailable or mismatched"
                        ),
                        error => panic!("{field}: unexpected public error: {error}"),
                    }
                    // Inspect causality only inside the owning crate; the
                    // public reader must continue redacting semantic details.
                    let forged: crate::runs::trial::eligibility::EligibilityDocument =
                        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                    let directory =
                        aiperf_core::fsio::artifact_file::open_run_directory(copied.path()).unwrap();
                    let references = forged.program_references().unwrap();
                    let files =
                        crate::runs::trial::eligibility::program_evidence::ProgramEvidenceFiles::reacquire(
                            &directory,
                            &references.iter().collect::<Vec<_>>(),
                        )
                        .unwrap();
                    let cause = forged.validate_program_evidence_with(&files).unwrap_err();
                    let expected = match field {
                        "image_id" | "image_emulation" => {
                            "original prepared Agent image differs or is missing"
                        }
                        "effective_workdir" => "original workdir differs or is missing",
                        "selected_verifier_image_id" => {
                            "original independent verifier image differs or is missing"
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(cause.to_string(), expected, "{field}");
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_prepared_create_failure_preserves_honest_unobserved_facts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fixture = prepared::prepared(false).await;
            fixture
                .state
                .arm_fault(crate::runs::trial::fake::FakeFault {
                    task: "prepared-oracle".into(),
                    op: crate::runs::trial::fake::FakeOperation::Create,
                    times: 1,
                });
            let sandbox = serde_json::from_value(
                serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
            )
            .unwrap();
            let key = crate::runs::trial::eligibility::EligibilityKey::for_tasks(
                &sandbox,
                None,
                None,
                &[&fixture.task],
            )
            .unwrap();
            let output = tempfile::tempdir().unwrap();
            let path = output.path().join("eligibility.json");
            let document = crate::runs::trial::eligibility::eligibility_command(
                &sandbox,
                key.clone(),
                &[fixture.task],
                &path,
                &fixture.provider,
                None,
            )
            .await
            .unwrap();
            assert_eq!(document.counts.eligible, 0);
            assert_eq!(document.counts.infrastructure_failed, 1);
            assert!(document.tasks[0].image_id.is_none());
            assert!(!document.complete);
            assert!(
                fixture
                    .state
                    .log()
                    .iter()
                    .all(|line| !line.starts_with("verify:"))
            );
            assert_eq!(fixture.state.live_containers(), 0);
            let loaded = crate::runs::trial::eligibility::read_existing(&path, &key)
                .unwrap()
                .unwrap();
            loaded.validate_program_evidence().unwrap();
            assert_eq!(loaded, document);
        })
        .await;
}
