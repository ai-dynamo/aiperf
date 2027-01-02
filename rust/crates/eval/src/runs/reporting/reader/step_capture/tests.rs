// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Persisted data-only consumer fixtures, not authenticated live writer or
//! actual provider/quiescence execution. Rewards use separately sealed evidence.

use super::*;
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::step::identity::{StepClosure, StepClosureRecord};
use crate::model::wire::step::result::StepCaptureReference;
use crate::model::wire::step::result::{ProgramAggregate, ProgramStepWitness};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::trial::record::{PatchApply, VerifyRecord};
use crate::runs::journal::EvalJournalRecord;
use crate::runs::scheduler::step_program::capture::QuiescedCaptureObservation;
use serde_json::json;
use sha2::{Digest as _, Sha256};

fn write(path: &Path, bytes: &[u8]) {
    aiperf_core::fsio::artifact_file::write_create_new(path, bytes).unwrap();
}

#[test]
fn non_step_journals_do_not_require_executable_plan_identity() {
    for case in [
        "non_step",
        "non_step_agent",
        "non_step_closed",
        "stale_opening",
        "stale_prior_opening",
        "wrong_generation",
        "malformed",
        "valid",
    ] {
        let root = tempfile::tempdir().unwrap();
        let plan = super::super::tests::write_dataset_eval_run_plan(root.path());
        let digest = plan.digest().unwrap();
        if case.starts_with("non_step") {
            let mut archived = serde_json::to_value(&plan).unwrap();
            archived["config"]["dataset"] = json!({
                "kind": "harbor", "lock": "non-step.lock.json", "visibility": "public"
            });
            assert!(
                serde_json::from_value::<crate::runs::scheduler::plan::EvalRunPlanDocument>(
                    archived.clone()
                )
                .is_err()
            );
            std::fs::write(
                root.path().join("plan.json"),
                serde_json::to_vec(&archived).unwrap(),
            )
            .unwrap();
        }
        let step = StepKey {
            attempt: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".into(),
                    task_id: "org__repo-1".into(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            plan_digest: digest.clone(),
            ordinal: 0,
        };
        let directory = step.attempt.directory().join("step-0").unwrap();
        for generation in 0..=1 {
            let mut events = vec![EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.into(),
                generation: if case == "wrong_generation" {
                    1
                } else {
                    generation
                },
                plan_digest: if case.starts_with("non_step")
                    || (case == "stale_opening" && generation == 1)
                    || (case == "stale_prior_opening" && generation == 0)
                {
                    "a".repeat(64)
                } else {
                    digest.clone()
                },
                comparability_key: plan.comparability_key.clone(),
                aiperf: "test".into(),
            }];
            if generation == 1 && case == "non_step_agent" {
                events.push(EvalJournalEvent::StepAgentRecorded {
                    step: step.clone(),
                    record: directory.join("session.json").unwrap(),
                });
            } else if generation == 1 && !matches!(case, "non_step" | "malformed") {
                events.push(EvalJournalEvent::StepClosed {
                    closure: StepClosureRecord::new(
                        step.clone(),
                        directory.join("verification.json").unwrap(),
                        None,
                        StepClosure::Closed {},
                    ),
                });
            }
            events.push(EvalJournalEvent::Closed { complete: false });
            let mut journal = Vec::new();
            for (seq, event) in events.into_iter().enumerate() {
                serde_json::to_writer(
                    &mut journal,
                    &EvalJournalRecord {
                        seq: seq as u64,
                        at_ns: seq as i64,
                        event,
                    },
                )
                .unwrap();
                journal.push(b'\n');
            }
            if case == "malformed" && generation == 1 {
                journal = b"{}\n".to_vec();
            }
            let name = if generation == 0 {
                "journal.jsonl"
            } else {
                "journal.1.jsonl"
            };
            write(&root.path().join(name), &journal);
        }
        match case {
            "non_step" => assert!(read(root.path()).unwrap().is_empty()),
            "valid" => assert_eq!(read(root.path()).unwrap().len(), 1),
            "malformed" => assert!(matches!(
                read(root.path()),
                Err(ReportError::Corrupt { reason, .. })
                    if reason == "step capture journal is invalid"
            )),
            _ => assert!(
                matches!(
                    read(root.path()),
                    Err(ReportError::Corrupt { reason, .. })
                        if reason == "step capture suite plan identity is invalid"
                ),
                "{case}"
            ),
        }
    }
}

#[test]
fn journal_selected_copies_report_loss_lateness_and_mismatch_without_changing_reward() {
    for (case, expected) in [
        ("baseline", StepCaptureStatus::Unavailable),
        ("missing_observation", StepCaptureStatus::Unavailable),
        ("swapped_observation", StepCaptureStatus::Mismatch),
        ("unrecorded_capture", StepCaptureStatus::Unrecorded),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut eval_run_plan = super::super::tests::write_dataset_eval_run_plan(root.path());
        eval_run_plan.tasks[0].name = "private-task".into();
        let plan_bytes = serde_json::to_vec_pretty(&eval_run_plan).unwrap();
        std::fs::write(root.path().join("plan.json"), &plan_bytes).unwrap();
        let plan_digest = eval_run_plan.digest().unwrap();
        assert_ne!(
            plan_digest,
            format!("{:x}", Sha256::digest(&plan_bytes)),
            "suite identity is not a raw pretty-file hash"
        );
        let key = TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "private-task".into(),
                repetition_index: 0,
            },
            trial_index: 0,
        };
        let reward = crate::model::wire::verifier::RewardDocument::new(BTreeMap::from([(
            "reward".to_owned(),
            1.25,
        )]))
        .unwrap();
        let mut program = ProgramAggregate {
            schema: "aiperf.eval.program-aggregate/1".into(),
            trial: key.clone(),
            plan_digest: plan_digest.clone(),
            strategy: "final".into(),
            required_steps: 2,
            settled: true,
            steps: Vec::new(),
            reward: Some(reward.clone()),
            diagnostic_reward: None,
        };
        let mut events = vec![EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation: 0,
            plan_digest: plan_digest.clone(),
            comparability_key: "fixture".into(),
            aiperf: "fixture".into(),
        }];
        let mut observation_path = std::path::PathBuf::new();
        for ordinal in 0..2 {
            let step = StepKey {
                attempt: key.clone(),
                plan_digest: plan_digest.clone(),
                ordinal,
            };
            let directory = key.directory().join(&format!("step-{ordinal}")).unwrap();
            std::fs::create_dir_all(root.path().join(directory.as_str())).unwrap();
            let mut session_step = step.clone();
            if case == "foreign_session" && ordinal == 1 {
                session_step.ordinal = 0;
            }
            let session = directory.join("session.json").unwrap();
            write(&root.path().join(session.as_str()), &serde_json::to_vec(&json!({"schema":"aiperf.eval.step-session/1", "step":session_step, "agent":null})).unwrap());
            events.push(EvalJournalEvent::StepAgentRecorded {
                step: step.clone(),
                record: session,
            });
            let capture = if ordinal == 0 || case == "unrecorded_capture" {
                None
            } else {
                let observation = QuiescedCaptureObservation {
                    schema: "aiperf.eval.quiesced-capture-observation/2".into(),
                    step: step.clone(),
                    observer_ordinal: ordinal,
                    original_task_id: "fixture-task".into(),
                    original_task_generation: "fixture-generation".into(),
                    agent_outcome_observed: false,
                    ordinary_agent_failure: None,
                    request_attribution: "unestablished".into(),
                };
                let bytes = serde_json::to_vec(&observation).unwrap();
                let relative = directory.join("capture-quiesced.json").unwrap();
                observation_path = root.path().join(relative.as_str());
                write(&observation_path, &bytes);
                Some(StepCaptureReference {
                    record: relative,
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                })
            };
            let verification = VerifyRecord::Verified {
                metrics: reward.metrics.clone(),
                exit_status: 0,
                apply: PatchApply::InPlace,
                reward_digest: "fixture".into(),
                is_reward_json: true,
            };
            let relative = key
                .directory()
                .join(&format!("verify-{ordinal}"))
                .unwrap()
                .join("verification.json")
                .unwrap();
            let path = root.path().join(relative.as_str());
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let report = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                path.parent().unwrap(),
                &serde_json::to_vec(&verification).unwrap(),
            )
            .unwrap();
            let witness = StepVerificationWitness {
                schema: "aiperf.eval.step-verification/1".into(),
                step: step.clone(),
                generation: ordinal,
                stop: None,
                agent: None,
                agent_failure: None,
                reference_solution: None,
                verification,
                report: Some(report),
                secondary_stage_failures: None,
                capture,
                teardown_errors: Vec::new(),
            };
            let bytes = serde_json::to_vec(&witness).unwrap();
            write(&path, &bytes);
            program.steps.push(ProgramStepWitness {
                step: step.clone(),
                record: relative.clone(),
                sha256: format!("{:x}", Sha256::digest(bytes)),
            });
            events.push(EvalJournalEvent::StepClosed {
                closure: StepClosureRecord::new(step, relative, Some(1.25), StepClosure::Closed {}),
            });
        }
        let parent = key.directory().join("verify-2").unwrap();
        let path = root.path().join(parent.as_str());
        std::fs::create_dir_all(&path).unwrap();
        let report = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
            &path,
            &serde_json::to_vec(&program).unwrap(),
        )
        .unwrap();
        let relative = parent.join("verification.json").unwrap();
        write(
            &root.path().join(relative.as_str()),
            &serde_json::to_vec(&json!({"program":program,"report":report})).unwrap(),
        );
        events.push(EvalJournalEvent::TrialFinished {
            key: key.clone(),
            classification: crate::model::report::classification::TrialClassification::Scored {
                passed: true,
                authority: crate::model::report::vocabulary::Authority::AiperfVerified,
            },
            reward: Some(1.25),
            record: relative.clone(),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        });
        events.push(EvalJournalEvent::Closed { complete: true });
        let mut journal = Vec::new();
        for (seq, event) in events.into_iter().enumerate() {
            serde_json::to_writer(
                &mut journal,
                &EvalJournalRecord {
                    seq: seq as u64,
                    at_ns: seq as i64,
                    event,
                },
            )
            .unwrap();
            journal.push(b'\n');
        }
        write(&root.path().join("journal.jsonl"), &journal);
        match case {
            "missing_observation" => std::fs::remove_file(&observation_path).unwrap(),
            "swapped_observation" => std::fs::write(&observation_path, b"{}").unwrap(),
            _ => {}
        }
        let readings = read(root.path()).unwrap();
        assert_eq!(readings.len(), 2, "{case}");
        assert_eq!(readings[0].status, StepCaptureStatus::Unrecorded, "{case}");
        assert_eq!(readings[1].status, expected, "{case}");
        assert_eq!(
            super::super::read_program_evidence(
                root.path(),
                &root.path().join(relative.as_str()),
                &key
            )
            .unwrap()
            .reward,
            Some(reward),
            "capture cannot change genuine sealed reward: {case}"
        );
        let mut plan = super::super::PlanView::empty_for_test();
        plan.task_ids = vec!["private-task".into()];
        plan.profile_ids = vec!["p".into()];
        let display = plan.display_id("private-task");
        let data = super::super::RunData {
            plan,
            profiles: BTreeMap::new(),
            journal_complete: Some(true),
            step_capture: readings,
        };
        let output = crate::runs::reporting::publish_report_data(root.path(), data).unwrap();
        for path in [&output.json_path, &output.markdown_path] {
            let public = std::fs::read_to_string(path).unwrap();
            assert!(public.contains(expected.label()), "{case}");
            assert!(public.contains(&display), "{case}");
            assert!(
                !public.contains("private-task")
                    && !public.contains("fixture-task")
                    && !public.contains("fixture-generation"),
                "{case}"
            );
        }
    }
}
