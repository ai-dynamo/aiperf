// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Data-only reader controls with actual sealed report bytes and journal DTOs.
//! These fixtures do not establish live Session, runtime or quiescence proof.

use super::*;
use crate::model::wire::artifact_capture::{ArtifactCaptureFileIdentity, ArtifactCaptureSeal};
use crate::model::wire::fresh_replay::StepInputSeal;
use crate::model::wire::step::identity::{StepClosure, StepClosureRecord, StepKey, StepSealRecord};
use crate::model::wire::step::result::{
    ProgramAggregate, ProgramStepWitness, StepVerificationWitness,
};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::record::agent::AgentOutcomeDocument;
use crate::model::wire::trial::record::{NoRewardCause, PatchApply};
use crate::model::wire::verifier::RewardDocument;
use crate::runs::journal::EvalJournalRecord;
use aiperf_core::model::agent::stop::AgentStopReason;
use serde_json::json;
use std::collections::BTreeMap;

struct Fixture {
    root: tempfile::TempDir,
    key: TrialKey,
    trial: std::path::PathBuf,
    reference: ProgramAggregateReference,
    events: Vec<EvalJournalEvent>,
    classification: TrialClassification,
    reward: Option<f64>,
}

impl Fixture {
    fn journal(&self) {
        let bytes: Vec<u8> = self
            .events
            .iter()
            .enumerate()
            .flat_map(|(seq, event)| {
                let mut bytes = serde_json::to_vec(&EvalJournalRecord {
                    seq: seq as u64,
                    at_ns: 0,
                    event: event.clone(),
                })
                .unwrap();
                bytes.push(b'\n');
                bytes
            })
            .collect();
        std::fs::write(self.root.path().join("journal.jsonl"), bytes).unwrap();
    }

    fn read(&self) -> Result<(TrialClassification, Option<f64>), ReportError> {
        read(self.root.path(), &self.trial, &self.key, &self.reference)
    }
}

fn fixture(is_failed: bool) -> Fixture {
    fixture_with_required(is_failed, 2)
}

fn fixture_with_required(is_failed: bool, required_steps: u32) -> Fixture {
    let root = tempfile::tempdir().unwrap();
    super::super::tests::write_minimal_plan(root.path());
    let plan = std::fs::read(root.path().join("plan.json")).unwrap();
    let plan_digest = format!("{:x}", Sha256::digest(&plan));
    let key = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".into(),
            task_id: "org__repo-1".into(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    let agent = AgentOutcome {
        stop: AgentStopReason::Submitted,
        counters: Default::default(),
        ledger: Default::default(),
        trajectory: None,
        submit_call: None,
        child_fault: None,
    };
    let mut program = ProgramAggregate {
        schema: "aiperf.eval.program-aggregate/1".into(),
        trial: key.clone(),
        plan_digest: plan_digest.clone(),
        strategy: "mean".into(),
        required_steps,
        settled: !is_failed,
        steps: Vec::new(),
        reward: None,
        diagnostic_reward: None,
    };
    let mut events = vec![
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation: 0,
            plan_digest: plan_digest.clone(),
            comparability_key: String::new(),
            aiperf: "fixture".into(),
        },
        EvalJournalEvent::TrialStarted {
            key: key.clone(),
            verify_only: false,
        },
    ];
    let mut rewards = Vec::new();
    let mut final_verification = None;
    for ordinal in 0..2 {
        let verification = if is_failed && ordinal == 1 {
            VerifyRecord::NoReward {
                cause: NoRewardCause::RewardAbsent,
                exit_status: Some(7),
            }
        } else {
            VerifyRecord::Verified {
                metrics: BTreeMap::from([(
                    "reward".into(),
                    if is_failed || ordinal == 1 { 1.0 } else { 0.0 },
                )]),
                exit_status: 0,
                apply: PatchApply::InPlace,
                reward_digest: format!("original-{ordinal}"),
                is_reward_json: true,
            }
        };
        let step = StepKey {
            attempt: key.clone(),
            plan_digest: plan_digest.clone(),
            ordinal,
        };
        let relative = key
            .directory()
            .join(&format!("verify-{ordinal}"))
            .unwrap()
            .join("verification.json")
            .unwrap();
        let path = root.path().join(relative.as_str());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let reward = match &verification {
            VerifyRecord::Verified { metrics, .. } => {
                Some(RewardDocument::new(metrics.clone()).unwrap())
            }
            _ => None,
        };
        let report = reward.as_ref().map(|_| {
            aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
                path.parent().unwrap(),
                &serde_json::to_vec(&verification).unwrap(),
            )
            .unwrap()
        });
        let witness = StepVerificationWitness {
            schema: "aiperf.eval.step-verification/1".into(),
            step: step.clone(),
            generation: ordinal,
            stop: Some(agent.stop),
            agent: Some(AgentOutcomeDocument::from_outcome(&agent)),
            agent_failure: None,
            reference_solution: None,
            verification: verification.clone(),
            report,
            secondary_stage_failures: None,
            capture: None,
            teardown_errors: Vec::new(),
        };
        let bytes = serde_json::to_vec(&witness).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        program.steps.push(ProgramStepWitness {
            step: step.clone(),
            record: relative.clone(),
            sha256: format!("{:x}", Sha256::digest(&bytes)),
        });
        // Explicit synthetic descriptor identities; not a live capture receipt.
        let file = ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        let seal = ArtifactCaptureSeal {
            version: 1,
            artifacts: 0,
            members: 0,
            descriptor: file.clone(),
            payloads: file.clone(),
            names: file,
        };
        events.push(EvalJournalEvent::StepSealed {
            seal: StepSealRecord::new(
                step.clone(),
                format!("step-{ordinal}"),
                StepInputSeal {
                    artifacts: seal,
                    fresh_replay: None,
                },
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                    b"fixture-verifier",
                ),
            ),
        });
        events.push(EvalJournalEvent::StepClosed {
            closure: StepClosureRecord::new(
                step,
                relative,
                reward
                    .as_ref()
                    .and_then(|reward| reward.metrics.get("reward").copied()),
                StepClosure::Closed {},
            ),
        });
        rewards.push(reward);
        final_verification = Some(verification);
    }
    program.reward = program.select(&rewards).unwrap();
    program.diagnostic_reward = program.select_diagnostic(&rewards).unwrap();
    if is_failed {
        assert_eq!(
            program.diagnostic_reward.as_ref().unwrap().metrics["reward"],
            1.0
        );
        assert!(program.reward.is_none());
    }
    let parent = key
        .directory()
        .join(&format!("verify-{required_steps}"))
        .unwrap()
        .join("verification.json")
        .unwrap();
    let path = root.path().join(parent.as_str());
    std::fs::create_dir(path.parent().unwrap()).unwrap();
    let report = aiperf_engine::kernel::agent::trajectory::seal_single_blob_store(
        path.parent().unwrap(),
        &serde_json::to_vec(&program).unwrap(),
    )
    .unwrap();
    let final_verification = final_verification.unwrap();
    let (classification, reward) =
        classify_program_execution(Some(&agent), &final_verification, &program, Some(report));
    let bytes = serde_json::to_vec(&json!({ "key":key, "generation":required_steps, "closing_step_ordinal":1, "program":program, "report":report, "classification":classification })).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let reference = ProgramAggregateReference {
        record: parent.clone(),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
    };
    let trial = root.path().join(key.directory().as_str());
    std::fs::write(
        trial.join("trial.json"),
        serde_json::to_vec(&json!({
            "task_id": key.repetition.task_id, "repetition_index":0, "trial_index":0, "stop":agent.stop,
            "verification":final_verification, "reward":reward, "program_reference":reference,
            "steps":[{"ordinal":0}, {"ordinal":1}],
        }))
        .unwrap(),
    )
    .unwrap();
    events.push(EvalJournalEvent::TrialFinished {
        key: key.clone(),
        classification,
        reward,
        record: parent,
        trajectory_sha256: None,
        stop: Some(agent.stop),
        frozen_patch: false,
        session_retire_errors: 0,
    });
    events.push(EvalJournalEvent::Closed {
        complete: !is_failed,
    });
    let fixture = Fixture {
        root,
        key,
        trial,
        reference,
        events,
        classification,
        reward,
    };
    fixture.journal();
    fixture
}

#[test]
fn distinct_mean_and_final_original_survive_report_readback() {
    let fixture = fixture(false);
    assert_eq!(fixture.read().unwrap(), (fixture.classification, Some(0.5)));
    let run = super::super::read_run_dir(fixture.root.path()).unwrap();
    assert_eq!(run.profiles["p"].tasks[0].repetitions[0].reward, Some(0.5));
    let root =
        super::super::read_json_artifact(&fixture.trial.join("trial.json"), MAX_TRIAL_JSON_BYTES)
            .unwrap();
    assert_eq!(root["verification"]["metrics"]["reward"], 1.0);
    assert_eq!(root["verification"]["reward_digest"], "original-1");
}

#[test]
fn completed_trial_disposition_cannot_displace_program_journal_verdict() {
    for state in ["complete", "cleanup_failed", "unclosed"] {
        let mut fixture = fixture(false);
        let path = fixture.trial.join("trial.json");
        let mut trial = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
        trial["completion"] = json!({
            "schema": "aiperf.eval.terminal-completion/1", "disposition": "completed"
        });
        std::fs::write(&path, serde_json::to_vec(&trial).unwrap()).unwrap();
        match state {
            "complete" => {}
            "cleanup_failed" => {
                *fixture.events.last_mut().unwrap() = EvalJournalEvent::Closed { complete: false };
                fixture.journal();
            }
            "unclosed" => {
                fixture.events.pop();
                fixture.journal();
            }
            _ => panic!("unexpected test case"),
        }
        let run = super::super::read_run_dir(fixture.root.path()).unwrap();
        assert_eq!(run.journal_complete, Some(state == "complete"), "{state}");
        assert_eq!(run.profiles["p"].tasks[0].repetitions[0].reward, Some(0.5));
        crate::runs::reporting::write_report(fixture.root.path()).unwrap();
        let report: Value = serde_json::from_slice(
            &std::fs::read(fixture.root.path().join("report.json")).unwrap(),
        )
        .unwrap();
        let profile = &report["profiles"]["p"];
        assert_eq!(profile["complete"], state == "complete", "{state}");
        assert_eq!(profile["infrastructure_failed"], 0);
        assert_eq!(profile["harness_faults"], 0);
    }
    // A newline-less tail is not an unclosed journal. The preliminary
    // completeness reader tolerates it, but the program route's final trial
    // read calls the strict journal reader, which refuses it as Corrupt before
    // any classification. Do not conflate the two states or weaken the reader.
    let mut fixture = fixture(false);
    let path = fixture.trial.join("trial.json");
    let mut trial = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
    trial["completion"] = json!({
        "schema": "aiperf.eval.terminal-completion/1", "disposition": "completed"
    });
    std::fs::write(&path, serde_json::to_vec(&trial).unwrap()).unwrap();
    fixture.events.pop();
    fixture.journal();
    use std::io::Write as _;
    std::fs::OpenOptions::new()
        .append(true)
        .open(fixture.root.path().join("journal.jsonl"))
        .unwrap()
        .write_all(b"{\"seq\":")
        .unwrap();
    assert!(
        matches!(
            super::super::read_run_dir(fixture.root.path()),
            Err(ReportError::Corrupt { .. })
        ),
        "a torn program journal is refused as Corrupt, not read as unclosed"
    );
}

#[test]
fn failed_mean_diagnostic_never_becomes_a_report_score() {
    let fixture = fixture(true);
    assert_eq!(fixture.reward, None);
    assert_eq!(fixture.read().unwrap(), (fixture.classification, None));
    let run = super::super::read_run_dir(fixture.root.path()).unwrap();
    assert_eq!(run.profiles["p"].tasks[0].repetitions[0].reward, None);
    assert!(!matches!(
        run.profiles["p"].tasks[0].repetitions[0].classification,
        TrialClassification::Scored { .. }
    ));
}

#[test]
fn early_no_reward_closing_witness_authenticates_exact_cause_and_exit() {
    for field in ["cause", "exit_status"] {
        let fixture = fixture_with_required(true, 3);
        assert_eq!(fixture.read().unwrap(), (fixture.classification, None));
        let path = fixture.trial.join("trial.json");
        let mut root = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
        root["verification"][field] = if field == "cause" {
            json!("reward_invalid")
        } else {
            json!(9)
        };
        std::fs::write(path, serde_json::to_vec(&root).unwrap()).unwrap();
        assert!(
            fixture.read().is_err(),
            "the actual closing witness owns {field} even in a stopped prefix"
        );
    }
}

#[test]
fn interrupted_program_keeps_original_verifier_diagnostic_without_a_parent_score() {
    let mut fixture = fixture(false);
    let path = fixture.trial.join("trial.json");
    let mut root = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
    let original = root["verification"].clone();
    root["reward"] = Value::Null;
    root["program_interrupted"] = json!(true);
    root.as_object_mut().unwrap().remove("program_reference");
    std::fs::write(&path, serde_json::to_vec(&root).unwrap()).unwrap();
    fixture.events.truncate(6);
    fixture.journal();
    let run = super::super::read_run_dir(fixture.root.path()).unwrap();
    assert_eq!(run.profiles["p"].tasks[0].repetitions[0].reward, None);
    assert!(!matches!(
        run.profiles["p"].tasks[0].repetitions[0].classification,
        TrialClassification::Scored { .. }
    ));
    let retained = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
    assert_eq!(retained["verification"], original);
}

/// The writer's cancelled true multi-step shape carries
/// `program_interrupted: true` without a terminal completion. (An explicit
/// one-step retains its singleton marker.) The reader must classify it exactly
/// as excluded/cancelled, not unscored, while the unclosed journal remains the
/// completeness authority.
#[test]
fn interrupted_program_with_recorded_interruption_classifies_excluded_cancelled() {
    let mut fixture = fixture(false);
    let path = fixture.trial.join("trial.json");
    let mut root = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
    let original = root["verification"].clone();
    root["reward"] = Value::Null;
    root["program_interrupted"] = json!(true);
    root.as_object_mut().unwrap().remove("program_reference");
    std::fs::write(&path, serde_json::to_vec(&root).unwrap()).unwrap();
    fixture.events.truncate(6);
    fixture.journal();
    let run = super::super::read_run_dir(fixture.root.path()).unwrap();
    let repetition = &run.profiles["p"].tasks[0].repetitions[0];
    assert_eq!(
        repetition.classification,
        TrialClassification::Excluded {
            reason: crate::model::report::classification::ExclusionReason::Cancelled,
        }
    );
    assert_eq!(repetition.reward, None);
    assert_eq!(
        run.journal_complete,
        Some(false),
        "the unclosed authored-program journal remains the completeness authority"
    );
    let retained = super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
    assert_eq!(retained["verification"], original);
    assert_eq!(retained["steps"], json!([{"ordinal": 0}, {"ordinal": 1}]));
}

#[test]
fn parent_hash_closure_order_and_original_final_verifier_fail_closed() {
    for case in [
        "parent_hash",
        "missing_closure",
        "late_closure",
        "foreign_closure",
        "final_verifier",
        "missing_reference",
        "missing_both_markers",
    ] {
        let mut fixture = fixture(false);
        match case {
            "parent_hash" => fixture.reference.sha256 = "0".repeat(64),
            "missing_closure" => {
                fixture.events.remove(3);
            }
            "late_closure" => {
                let closure = fixture.events.remove(5);
                fixture.events.insert(6, closure);
            }
            "foreign_closure" => {
                if let EvalJournalEvent::StepClosed { closure } = &mut fixture.events[3] {
                    closure.step.plan_digest = "b".repeat(64);
                }
            }
            "final_verifier" | "missing_reference" | "missing_both_markers" => {
                let path = fixture.trial.join("trial.json");
                let mut root =
                    super::super::read_json_artifact(&path, MAX_TRIAL_JSON_BYTES).unwrap();
                if case == "final_verifier" {
                    root["verification"]["metrics"]["reward"] = json!(0.5);
                } else {
                    root.as_object_mut().unwrap().remove("program_reference");
                    if case == "missing_both_markers" {
                        root.as_object_mut().unwrap().remove("steps");
                    }
                }
                std::fs::write(path, serde_json::to_vec(&root).unwrap()).unwrap();
            }
            _ => panic!("unexpected test case"),
        }
        fixture.journal();
        if case.starts_with("missing_") && case != "missing_closure" {
            assert!(
                super::super::read_run_dir(fixture.root.path()).is_err(),
                "{case}"
            );
        } else {
            assert!(fixture.read().is_err(), "{case}");
        }
    }
}

#[test]
fn descriptive_reference_detection_tolerates_a_torn_tail_without_repair() {
    let mut fixture = fixture(false);
    let trial_path = fixture.trial.join("trial.json");
    let mut trial = super::super::read_json_artifact(&trial_path, MAX_TRIAL_JSON_BYTES).unwrap();
    let trial_object = trial.as_object_mut().unwrap();
    trial_object.remove("program_reference");
    trial_object.remove("steps");
    std::fs::write(&trial_path, serde_json::to_vec(&trial).unwrap()).unwrap();
    fixture.events.pop();
    fixture.journal();

    let journal_path = fixture.root.path().join("journal.jsonl");
    use std::io::Write as _;
    std::fs::OpenOptions::new()
        .append(true)
        .open(&journal_path)
        .unwrap()
        .write_all(b"{\"seq\":")
        .unwrap();
    let torn = std::fs::read(&journal_path).unwrap();

    assert!(requires_reference(fixture.root.path(), &fixture.key).unwrap());
    let error = super::super::read_run_dir(fixture.root.path()).unwrap_err();
    assert!(
        matches!(
            error,
            ReportError::Corrupt { ref reason, .. }
                if reason == "original program journal requires separate parent evidence"
        ),
        "the descriptive reader must reach its consumer's missing-parent verdict: {error}"
    );
    assert_eq!(std::fs::read(&journal_path).unwrap(), torn);
}

#[test]
fn descriptive_reference_detection_enforces_the_torn_record_bound() {
    let mut fixture = fixture(false);
    let trial_path = fixture.trial.join("trial.json");
    let mut trial = super::super::read_json_artifact(&trial_path, MAX_TRIAL_JSON_BYTES).unwrap();
    let trial_object = trial.as_object_mut().unwrap();
    trial_object.remove("program_reference");
    trial_object.remove("steps");
    std::fs::write(&trial_path, serde_json::to_vec(&trial).unwrap()).unwrap();
    fixture.events.pop();
    fixture.journal();

    let journal_path = fixture.root.path().join("journal.jsonl");
    let mut torn = std::fs::read(&journal_path).unwrap();
    torn.resize(torn.len() + crate::runs::journal::MAX_RECORD_BYTES, b'x');
    std::fs::write(&journal_path, &torn).unwrap();
    assert!(requires_reference(fixture.root.path(), &fixture.key).unwrap());
    let error = super::super::read_run_dir(fixture.root.path()).unwrap_err();
    assert!(
        matches!(
            error,
            ReportError::Corrupt { ref reason, .. }
                if reason == "original program journal requires separate parent evidence"
        ),
        "the maximum bounded torn suffix preserves the normal consumer verdict: {error}"
    );

    torn.push(b'x');
    std::fs::write(&journal_path, &torn).unwrap();
    assert!(requires_reference(fixture.root.path(), &fixture.key).is_err());
    assert_eq!(std::fs::read(&journal_path).unwrap(), torn);
}
