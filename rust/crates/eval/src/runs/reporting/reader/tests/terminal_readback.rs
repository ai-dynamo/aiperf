// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-extracted raw producer, writer and strict terminal reader controls.

use crate::capture::run_config::SandboxConfig;
use crate::model::wire::external_agent::ExternalTerminalRecord;
use crate::model::wire::policy::PhaseNetwork;
use crate::model::wire::policy::TrialNetworks;
use crate::model::wire::policy::{VerifierEgress, VerifyMode};
use crate::model::wire::task::runtime::{CommandState, OwnedTaskIdentity, SettlementCause};
use crate::model::wire::trial::clock::{TrialClock, TrialClockDomain};
use crate::model::wire::trial::record::VerifyRecord;
use crate::model::wire::trial::stage::TrialStage;
use crate::runs::run_plan::write_trial_json;
use crate::runs::trial::{TrialRecord, harbor_trial_fields};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::*;

fn facts(state: CommandState) -> ExternalTerminalRecord {
    crate::model::wire::external_agent::ExternalTerminalRecord::new(
        ArtifactDigest::from_bytes(b"fixture-session"),
        ArtifactDigest::from_bytes(b"fixture-receipt"),
        OwnedTaskIdentity {
            task_id: "task-dispatch".into(),
            backend: "fixture".into(),
            site: "local-fixture".into(),
            resource: "task".into(),
            generation: "generation-1".into(),
            container_generation: None,
            container: "task".into(),
            image: "fixture@sha256:identity".into(),
        },
        "reporting-fixture-command".to_owned(),
        state,
    )
    .unwrap()
}

fn sandbox(verify: VerifyMode, verifier_egress: VerifierEgress) -> SandboxConfig {
    SandboxConfig {
        extra_docker_compose: Vec::new(),
        force_build: false,
        verify,
        verifier_egress,
        image_ledger: None,
        image: None,
        workdir: None,
        backend: Default::default(),
        source_cache: None,
        offline_images: None,
        kubernetes: None,
    }
}

fn written_attempt(terminal: Option<ExternalTerminalRecord>) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    write_minimal_plan(dir.path());
    let trial = dir.path().join("trials/p/org__repo-1/rep-0/trial-0");
    std::fs::create_dir_all(&trial).unwrap();
    let mut record = TrialRecord::failed(TrialStage::Agent, "reporting fixture");
    record.verification = VerifyRecord::NotRun {};
    record.external_terminal = terminal;
    let fields = harbor_trial_fields(
        &sandbox(VerifyMode::Authored, VerifierEgress::None),
        TrialNetworks {
            agent: PhaseNetwork::NoNetwork,
            verifier: PhaseNetwork::NoNetwork,
        },
        &record,
        0,
    )
    .unwrap();
    write_trial_json(
        &trial,
        "org__repo-1",
        None,
        &TrialClock {
            domain: TrialClockDomain::Virtual,
            utc_anchor: None,
        },
        fields,
    )
    .unwrap();
    (dir, trial)
}

#[test]
fn terminal_raw_writer_and_protected_reader_preserve_exact_facts() {
    for state in [
        CommandState::Exited { exit_code: 0 },
        CommandState::Settled {
            exit_code: 137,
            cause: SettlementCause::Cancelled,
        },
        CommandState::Settled {
            exit_code: 137,
            cause: SettlementCause::Deadline,
        },
        CommandState::Settled {
            exit_code: 137,
            cause: SettlementCause::Quiescence,
        },
    ] {
        let facts = facts(state);
        let (dir, trial) = written_attempt(Some(facts.clone()));
        let document: Value =
            serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
        assert_eq!(
            document["external_terminal"],
            serde_json::to_value(&facts).unwrap()
        );
        for field in ["stop", "counters", "ledger", "trajectory"] {
            assert_eq!(document.get(field), Some(&Value::Null));
        }
        let wire = read_trial_json(&trial, false).unwrap().unwrap();
        assert_eq!(wire.external_terminal.as_ref(), Some(&facts));
        let run = read_run_dir(dir.path()).unwrap();
        let data = &run.profiles["p"].tasks[0].repetitions[0];
        assert_eq!(data.external_terminal.as_ref(), Some(&facts));
        assert_eq!(data.stop, None);
        assert_eq!(data.counters, None);
        assert_eq!(data.reward, None);
    }
    let (dir, trial) = written_attempt(None);
    let document: Value =
        serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
    assert!(document.get("external_terminal").is_none());
    assert!(
        read_trial_json(&trial, false)
            .unwrap()
            .unwrap()
            .external_terminal
            .is_none()
    );
    assert!(
        read_run_dir(dir.path()).unwrap().profiles["p"].tasks[0].repetitions[0]
            .external_terminal
            .is_none()
    );
}

#[test]
fn terminal_reader_rejects_strict_record_mutations_and_native_conflicts() {
    let (dir, trial) = written_attempt(Some(facts(CommandState::Exited { exit_code: 0 })));
    let path = trial.join("trial.json");
    let document: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (field, value) in [
        ("schema_version", serde_json::json!(2)),
        ("command_id", serde_json::json!("")),
        ("command_id", serde_json::json!(" \t\n")),
        ("state", serde_json::json!({"kind":"running"})),
        (
            "state",
            serde_json::json!({"kind":"settled","exit_code":137,"cause":"private-cause-canary"}),
        ),
        (
            "state",
            serde_json::json!({"kind":"exited","exit_code":0,"unknown":true}),
        ),
        ("unknown", serde_json::json!(true)),
    ] {
        let mut invalid = document.clone();
        invalid["external_terminal"][field] = value;
        std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        let error = read_run_dir(dir.path()).unwrap_err();
        assert!(!error.to_string().contains("private-cause-canary"));
    }
    let mut invalid = document.clone();
    invalid["external_terminal"]["identity"]["unknown"] = serde_json::json!(true);
    std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
    assert!(read_run_dir(dir.path()).is_err());
    for (field, value) in [
        ("stop", serde_json::json!("submitted")),
        (
            "counters",
            serde_json::to_value(AgentCounters::default()).unwrap(),
        ),
        (
            "ledger",
            serde_json::json!({"wall_time_ns":0,"queue_ns":0,"provision_ns":0,"backoff_ns":0,"sink_ns":0}),
        ),
        (
            "trajectory",
            serde_json::json!({"sha256":"aa".repeat(32),"records":0}),
        ),
        (
            "child_fault",
            serde_json::to_value(ChildFault::ProviderFailed {
                class: aiperf_core::model::agent::stop::ProviderFailureClass::Unavailable,
            })
            .unwrap(),
        ),
        (
            "agent",
            serde_json::to_value(
                crate::model::wire::trial::record::agent::AgentOutcomeDocument {
                    stop: AgentStopReason::Submitted,
                    counters: AgentCounters::default(),
                    ledger: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    child_fault: None,
                },
            )
            .unwrap(),
        ),
    ] {
        let mut invalid = document.clone();
        invalid[field] = value;
        std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert!(read_run_dir(dir.path()).is_err());
    }
}

#[test]
fn terminal_presence_matches_existing_native_stage_failure_semantics() {
    use aiperf_core::model::agent::stop::InfrastructureCause;
    for stage in ["provision", "agent"] {
        for execution in ["absent", "session", "terminal"] {
            let terminal = (execution == "terminal").then(|| {
                facts(CommandState::Settled {
                    exit_code: 137,
                    cause: SettlementCause::Cancelled,
                })
            });
            let (dir, trial) = written_attempt(terminal.clone());
            let path = trial.join("trial.json");
            let mut document: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            if execution == "session" {
                document["stop"] = serde_json::json!("submitted");
            }
            document["verification"] =
                serde_json::json!({"kind":"failed","stage":stage,"reason":"diagnostic"});
            std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
            let run = read_run_dir(dir.path()).unwrap();
            let data = &run.profiles["p"].tasks[0].repetitions[0];
            assert_eq!(
                data.classification,
                TrialClassification::InfrastructureFailed {
                    cause: if execution == "absent" {
                        InfrastructureCause::EnvironmentOpen
                    } else {
                        InfrastructureCause::ContainerLost
                    },
                    trials: 1,
                }
            );
            assert_eq!(data.reward, None);
            assert_eq!(data.external_terminal, terminal);
            assert_eq!(
                data.stop,
                (execution == "session").then_some(AgentStopReason::Submitted)
            );
        }
    }
}

#[test]
fn suite_context_refuses_terminal_seed_fields_even_without_results() {
    for has_results in [false, true] {
        for terminal in [
            Value::Null,
            serde_json::to_value(facts(CommandState::Exited { exit_code: 0 })).unwrap(),
            serde_json::json!({"private-canary":"malformed"}),
        ] {
            let (dir, trial) = written_attempt(None);
            write_dataset_eval_run_plan(dir.path());
            let path = trial.join("trial.json");
            let mut document: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            document["external_terminal"] = terminal;
            std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
            if has_results {
                std::fs::write(dir.path().join("results.jsonl"), b"").unwrap();
            }
            let error = read_run_dir(dir.path()).unwrap_err();
            assert!(!error.to_string().contains("private-canary"));
        }
    }
}

#[test]
fn terminal_presence_alone_never_supplies_verifier_authority() {
    use crate::model::report::classification::{ExclusionReason, UnscoredReason};
    for (verification, expected) in [
        (
            None,
            TrialClassification::Unscored {
                reason: UnscoredReason::VerifierNotApplicable,
            },
        ),
        (
            Some(serde_json::json!({"kind":"not_run"})),
            TrialClassification::Unscored {
                reason: UnscoredReason::NoVerifierInput,
            },
        ),
        (
            Some(serde_json::json!({"kind":"verified","metrics":{}})),
            TrialClassification::Excluded {
                reason: ExclusionReason::InvalidVerifier,
            },
        ),
    ] {
        let (dir, trial) = written_attempt(Some(facts(CommandState::Exited { exit_code: 0 })));
        let path = trial.join("trial.json");
        let mut document: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        match verification {
            Some(value) => document["verification"] = value,
            None => {
                document.as_object_mut().unwrap().remove("verification");
            }
        }
        std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
        let run = read_run_dir(dir.path()).unwrap();
        let data = &run.profiles["p"].tasks[0].repetitions[0];
        assert_eq!(data.classification, expected);
        assert_eq!(data.reward, None);
        assert!(data.stop.is_none());
        assert!(data.counters.is_none());
    }
}

#[test]
fn suite_schema_refuses_reserved_terminal_fields_before_decoding() {
    let key = crate::model::wire::trial::identity::TrialKey {
        repetition: crate::model::wire::trial::identity::RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "org__repo-1".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    let document =
        |child_fault: Option<ChildFault>| crate::runs::scheduler::trial_worker::TrialDocument {
            verification_authority: None,
            schema: crate::model::core::TRIAL_SCHEMA.to_owned(),
            key: key.clone(),
            image_id: None,
            image_emulation: None,
            effective_workdir: None,
            selected_verifier_image_id: None,
            verifier_image_id: None,
            artifacts: None,
            base_commit: None,
            base_tree: None,
            agent: Some(
                crate::model::wire::trial::record::agent::AgentOutcomeDocument {
                    stop: AgentStopReason::Submitted,
                    counters: AgentCounters::default(),
                    ledger: Default::default(),
                    trajectory: None,
                    submit_call: None,
                    child_fault,
                },
            ),
            external_agent: None,
            provider_setup: None,
            patch: None,
            client_capture: None,
            token_source: None,
            clock: None,
        };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("trial.json");
    let baseline = serde_json::to_value(document(None)).unwrap();
    std::fs::write(&path, serde_json::to_vec(&baseline).unwrap()).unwrap();
    assert!(read_trial_json(dir.path(), false).unwrap().is_some());
    for terminal in [
        Value::Null,
        serde_json::to_value(facts(CommandState::Exited { exit_code: 0 })).unwrap(),
        serde_json::json!({"private-canary":"malformed"}),
    ] {
        let mut value = baseline.clone();
        value["agent"] = Value::Null;
        value["external_terminal"] = terminal;
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let error = read_trial_json(dir.path(), false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("external terminal suite records are unsupported")
        );
        assert!(!error.to_string().contains("private-canary"));
    }
}

#[test]
fn results_presence_alone_refuses_terminal_seed_fields() {
    for terminal in [
        Value::Null,
        serde_json::to_value(facts(CommandState::Exited { exit_code: 0 })).unwrap(),
    ] {
        let (dir, trial) = written_attempt(None);
        let path = trial.join("trial.json");
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["external_terminal"] = terminal;
        value["unrelated_historical_extra"] = serde_json::json!(true);
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(read_run_dir(dir.path()).is_ok());
        std::fs::write(dir.path().join("results.jsonl"), b"").unwrap();
        let error = read_run_dir(dir.path()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("external terminal suite records are unsupported")
        );
    }
}

#[test]
fn terminal_seed_duplicates_cannot_be_normalized_away() {
    let (dir, trial) = written_attempt(Some(facts(CommandState::Exited { exit_code: 0 })));
    let path = trial.join("trial.json");
    let baseline = std::fs::read_to_string(&path).unwrap();
    for duplicate in [
        baseline.replacen(
            "\"generation\":",
            "\"generation\":\"private-generation-canary\",\"generation\":",
            1,
        ),
        format!(
            "{},\"external_terminal\":null}}",
            baseline.trim().strip_suffix('}').unwrap()
        ),
    ]
    .into_iter()
    .chain(
        ["ledger", "trajectory", "child_fault", "agent"]
            .into_iter()
            .flat_map(|field| {
                [
                    format!(
                        "{{\"{field}\":\"private-duplicate-canary\",\"{field}\":null,{}",
                        baseline.trim().strip_prefix('{').unwrap()
                    ),
                    format!(
                        "{{\"{field}\":null,\"{field}\":null,{}",
                        baseline.trim().strip_prefix('{').unwrap()
                    ),
                ]
            }),
    ) {
        assert_ne!(duplicate, baseline);
        std::fs::write(&path, duplicate).unwrap();
        let error = read_run_dir(dir.path()).unwrap_err();
        assert!(!error.to_string().contains("private-generation-canary"));
        assert!(!error.to_string().contains("private-duplicate-canary"));
    }
}
