// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-byte terminal plan admission and field-wise model-comparison inputs.

use super::*;
use crate::runs::run_plan::classification::PlanDiscriminator;
use crate::runs::run_plan::terminal::{TERMINAL_PLAN_SCHEMA, TerminalPlanV1};

pub(super) fn try_read(path: &Path, bytes: &[u8]) -> Result<Option<PlanView>, ReportError> {
    // Inspect original bytes, not Value: duplicate identity fields cannot select a different reader.
    let header: PlanDiscriminator =
        serde_json::from_slice(bytes).map_err(|_| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "invalid plan schema/discriminator".into(),
        })?;
    if header.schema.as_deref() != Some(TERMINAL_PLAN_SCHEMA) {
        return Ok(None);
    }
    if header.kind.is_some() {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "direct terminal plan has an unexpected kind discriminator".into(),
        });
    }
    let plan = TerminalPlanV1::from_slice(bytes).map_err(|_| ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "invalid direct terminal plan".into(),
    })?;
    let fields = plan.fields();
    #[cfg(not(unix))]
    check_unrecorded_input_archive(path, fields.input_archive.is_some())?;
    #[cfg(unix)]
    {
        let root = path.parent().unwrap_or_else(|| Path::new("."));
        let directory =
            aiperf_core::fsio::artifact_file::open_run_directory(root).map_err(|_| {
                ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "invalid terminal input archive directory".into(),
                }
            })?;
        crate::runs::run_plan::terminal_inputs::read_terminal_input_archive(&directory, bytes)
            .map_err(|_| ReportError::Corrupt {
                path: path.display().to_string(),
                reason: "invalid terminal input archive".into(),
            })?;
    }
    let storage = fields.trial_key.repetition.task_id.clone();
    let hash_key = parse_hash_key(&fields.report_hash_key, path)?;
    let comparability = comparison_fields(path, &plan)?;
    Ok(Some(PlanView {
        is_suite: false,
        hash_key,
        configured_repetitions: 1,
        task_ids: vec![storage.clone()],
        task_names: BTreeMap::from([(storage.clone(), fields.source.name.clone())]),
        profile_ids: vec![fields.trial_key.repetition.endpoint_profile_id.clone()],
        comparability,
        comparability_key: None,
        visibility_public: fields.is_public,
        public_tasks: BTreeSet::new(),
        private_tasks: BTreeSet::new(),
        task_checksums: if fields.source.harbor_sha256.is_empty() {
            BTreeMap::new()
        } else {
            BTreeMap::from([(storage.clone(), fields.source.harbor_sha256.clone())])
        },
        eligibility_key: None,
        environment: None,
        seed_emulation: None,
        seed_verifier_emulation: None,
        seed_compose_cache_observation: None,
        seed_platform_unrecorded: false,
        seed_runtime: None,
        has_archival_dataset_projection: false,
        terminal_runtime: Some(fields.runtime.clone()),
        terminal_policy: Some(fields.policy.clone()),
    }))
}

// This only establishes absence; pathname inspection cannot validate an archive.
#[cfg(any(not(unix), test))]
fn check_unrecorded_input_archive(path: &Path, has_archive: bool) -> Result<(), ReportError> {
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    if has_archive
        || !matches!(
            std::fs::symlink_metadata(root.join(crate::runs::run_plan::terminal_inputs::TERMINAL_INPUT_MANIFEST_FILE)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound
        )
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "descriptor-relative terminal input archival is unavailable".into(),
        });
    }
    Ok(())
}

fn comparison_fields(
    path: &Path,
    plan: &TerminalPlanV1,
) -> Result<BTreeMap<String, String>, ReportError> {
    let fields = plan.fields();
    let invalid = || ReportError::Corrupt {
        path: path.display().to_string(),
        reason: "invalid terminal comparison projection".into(),
    };
    let mut policy = serde_json::to_value(fields.policy.fields()).map_err(|_| invalid())?;
    policy
        .as_object_mut()
        .ok_or_else(invalid)?
        .remove("operator_model_label");
    let mut trial = serde_json::to_value(&fields.trial).map_err(|_| invalid())?;
    let trial_fields = trial.as_object_mut().ok_or_else(invalid)?;
    // The policy digest and model both bind declared A/B labels; compare the actual remaining inputs.
    trial_fields.remove("model");
    trial_fields.remove("policy");
    Ok(BTreeMap::from([
        ("schema".into(), TERMINAL_PLAN_SCHEMA.into()),
        (
            "configuration_schema".into(),
            fields.configuration_schema.clone(),
        ),
        (
            "terminal_source".into(),
            canonical_string(&serde_json::to_value(&fields.source).map_err(|_| invalid())?),
        ),
        ("terminal_policy".into(), canonical_string(&policy)),
        ("terminal_trial".into(), canonical_string(&trial)),
        (
            "runtime".into(),
            canonical_string(&serde_json::to_value(&fields.runtime).map_err(|_| invalid())?),
        ),
        ("verify".into(), "separate_declared_artifacts".into()),
    ]))
}

pub(super) fn reject_suite_inputs(run_dir: &Path, accepted: bool) -> Result<(), ReportError> {
    if accepted {
        return Err(ReportError::Corrupt {
            path: run_dir.display().to_string(),
            reason: "direct terminal plan has no suite admission".into(),
        });
    }
    for name in ["results.jsonl", "journal.jsonl", "eligibility.json"] {
        let path = run_dir.join(name);
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {
                return Err(ReportError::Corrupt {
                    path: path.display().to_string(),
                    reason: "suite input conflicts with direct terminal plan ownership".into(),
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(ReportError::io("inspecting", &path, error)),
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct TerminalTrialObservations {
    schema: Option<String>,
    stop: Option<Value>,
    counters: Option<Value>,
    ledger: Option<Value>,
    trajectory: Option<Value>,
    child_fault: Option<Value>,
    agent: Option<Value>,
}

pub(super) fn validate_trial_bytes(path: &Path, bytes: &[u8]) -> Result<(), ReportError> {
    // Reserved observation fields are checked before Value can normalize duplicates.
    let fields: TerminalTrialObservations =
        serde_json::from_slice(bytes).map_err(|_| ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "ambiguous direct terminal trial observations".into(),
        })?;
    if fields.schema.as_deref() == Some(crate::model::core::TRIAL_SCHEMA)
        || [
            fields.stop,
            fields.counters,
            fields.ledger,
            fields.trajectory,
            fields.child_fault,
            fields.agent,
        ]
        .into_iter()
        .any(|field| field.is_some())
    {
        return Err(ReportError::Corrupt {
            path: path.display().to_string(),
            reason: "direct terminal plan contradicts native or suite trial evidence".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::run_config::SandboxConfig;
    use crate::execution::contracts::terminal_identity::{
        policy::*, test_support::terminal_association_fixture,
    };
    use crate::model::report::classification::{ExclusionReason, TrialClassification};
    use crate::model::wire::external_agent::ExternalTerminalRecord;
    use crate::model::wire::policy::{PhaseNetwork, TrialNetworks, VerifierEgress, VerifyMode};
    use crate::model::wire::task::runtime::{CommandState, OwnedTaskIdentity};
    use crate::model::wire::trial::clock::{TrialClock, TrialClockDomain};
    use crate::model::wire::trial::record::VerifyRecord;
    use crate::model::wire::trial::stage::TrialStage;
    use crate::runs::run_plan::terminal::{TerminalPlanInputs, TerminalPlanSource};
    use crate::runs::run_plan::write_trial_json;
    use crate::runs::trial::{TrialRecord, harbor_trial_fields};
    use aiperf_core::digest::artifact_digest::ArtifactDigest;

    #[test]
    fn unrecorded_input_archive_requires_marker_absence() {
        let root = tempfile::tempdir().unwrap();
        let plan = root.path().join("plan.json");
        assert!(check_unrecorded_input_archive(&plan, false).is_ok());
        assert!(check_unrecorded_input_archive(&plan, true).is_err());
        let marker = root
            .path()
            .join(crate::runs::run_plan::terminal_inputs::TERMINAL_INPUT_MANIFEST_FILE);
        std::fs::write(&marker, b"{}").unwrap();
        assert!(check_unrecorded_input_archive(&plan, false).is_err());
        std::fs::remove_file(&marker).unwrap();
        std::fs::create_dir(&marker).unwrap();
        assert!(check_unrecorded_input_archive(&plan, false).is_err());
        std::fs::remove_dir(&marker).unwrap();
        // A non-directory parent makes the existence check indeterminate, not absent.
        std::fs::write(&marker, b"not a directory").unwrap();
        assert!(check_unrecorded_input_archive(&marker.join("plan.json"), false).is_err());
    }

    fn write_fixture(
        root: &Path,
        label: &str,
        model: &str,
        public: bool,
        scope: Option<ArtifactDigest>,
        seed: u64,
    ) -> TerminalPlanV1 {
        let (imported, association) = terminal_association_fixture(false);
        let mut fields = association.policy.fields().clone();
        fields.operator_model_label = crate::model::core::ModelIdentity::new(label, model).unwrap();
        if let Some(namespace) = scope {
            fields.effective_inputs =
                TerminalInputQualification::OpaqueRunScopedInputs { namespace };
        }
        let policy = TerminalPolicyV1::try_from(fields).unwrap();
        let mut trial = association.trial;
        trial.model = policy.fields().operator_model_label.clone();
        trial.policy = crate::model::core::PolicyIdentity::new(policy.identity_digest());
        trial.seed = seed;
        let name = "private/\u{03bb}";
        let source = TerminalPlanSource {
            name: name.to_owned(),
            ordinal: 0,
            dataset_name: String::new(),
            lock_sha256: String::new(),
            selection_sha256: String::new(),
            harbor_sha256: String::new(),
            source_digest: imported.report.source_digest.clone(),
            normalized_package_digest: imported.report.normalized_digest.clone(),
        };
        crate::runs::run_plan::terminal::write_terminal_plan(
            root,
            TerminalPlanInputs {
                input_archive: None,
                configuration_schema: "aiperf.eval/1".into(),
                source,
                is_public: public,
                policy,
                runtime: association.runtime,
                trial,
            },
        )
        .unwrap()
    }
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
        let plan = write_fixture(dir.path(), "p", "model", false, None, 7);
        let storage = &plan.fields().trial_key.repetition.task_id;
        let trial = dir
            .path()
            .join("trials/p")
            .join(storage)
            .join("rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        let mut record = TrialRecord::failed(TrialStage::Agent, "reporting fixture");
        record.verification = VerifyRecord::NotRun {};
        record.external_terminal = terminal;
        let fields = harbor_trial_fields(
            &sandbox(VerifyMode::Authored, VerifierEgress::Authored),
            TrialNetworks {
                agent: PhaseNetwork::Public,
                verifier: PhaseNetwork::Public,
            },
            &record,
            0,
        )
        .unwrap();
        write_trial_json(
            &trial,
            storage,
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

    /// Writes one terminal closure with the given disposition and no verifier
    /// input. Both completed-but-unscored and interrupted closures are valid.
    fn written_closure(disposition: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let plan = write_fixture(dir.path(), "p", "model", false, None, 7);
        let storage = plan.fields().trial_key.repetition.task_id.clone();
        let trial = dir
            .path()
            .join("trials/p")
            .join(&storage)
            .join("rep-0/trial-0");
        std::fs::create_dir_all(&trial).unwrap();
        let record = serde_json::json!({
            "task_id": storage,
            "repetition_index": 0,
            "trial_index": 0,
            "stop": null,
            "counters": null,
            "ledger": null,
            "trajectory": null,
            "sandbox": {
                "verify": "authored",
                "verifier_egress": "authored",
                "verifier_network": "public",
                "egress_assertion": "enforced",
                "agent_network": "public"
            },
            "image_id": null,
            "verification": { "kind": "not_run" },
            "reward": null,
            "teardown_errors": [],
            "leaked_environments": 0,
            "agent_kind": "external",
            "capture": "missing",
            "model_metrics": "absent",
            "artifacts": [],
            "completion": {
                "schema": "aiperf.eval.terminal-completion/1",
                "disposition": disposition
            }
        });
        std::fs::write(
            trial.join("trial.json"),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
        dir
    }

    /// An operator-interrupted direct-terminal run must not read as a complete
    /// run. The closure is that route's only durable lifecycle record, and
    /// `interrupted` is the cancellation fact the verification terminal
    /// (`not_run`) cannot express: without reading it, the trial read as
    /// valid-but-unscored evidence (whose contract requires a finished agent)
    /// and the profile read `complete: true` beside the run's own exit code
    /// 130 and the live view's "interrupted or unresolved, never complete".
    /// The report goes one step past the live view here: the live view leaves
    /// an interrupted closure unresolved (no `GenerationClosed`), while the
    /// report records the affirmative `incomplete` close — both are
    /// `complete: false`, and the assertion below pins the report's stronger
    /// three-state so the two cannot drift silently.
    #[test]
    fn interrupted_terminal_closure_is_excluded_and_incomplete() {
        let dir = written_closure("interrupted");
        let run = read_run_dir(dir.path()).unwrap();
        let rep = &run.profiles["p"].tasks[0].repetitions[0];
        assert_eq!(
            rep.classification,
            TrialClassification::Excluded {
                reason: ExclusionReason::Cancelled,
            },
            "an interrupted closure is the operator cancellation it records"
        );

        crate::runs::reporting::write_report(dir.path()).unwrap();
        let report: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap())
                .unwrap();
        let profile = &report["profiles"]["p"];
        assert_eq!(profile["excluded"], serde_json::json!(1));
        assert_eq!(profile["unscored"], serde_json::json!(0));
        assert_eq!(
            profile["complete"],
            serde_json::json!(false),
            "an interrupted run is not complete: {profile}"
        );
        assert_eq!(
            profile["completion"],
            serde_json::json!("incomplete"),
            "the report records an affirmative incomplete close for an \
             interrupted closure, where the live view leaves it unresolved: {profile}"
        );
    }

    #[test]
    fn completed_terminal_closure_is_complete_even_without_a_score() {
        let dir = written_closure("completed");
        let run = read_run_dir(dir.path()).unwrap();
        assert_eq!(run.journal_complete, Some(true));
        crate::runs::reporting::write_report(dir.path()).unwrap();
        let report: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap())
                .unwrap();
        let profile = &report["profiles"]["p"];
        assert_eq!(profile["complete"], true);
        assert_eq!(profile["completion"], "complete");
        assert_eq!(profile["unscored"], 1);
        let markdown = std::fs::read_to_string(dir.path().join("report.md")).unwrap();
        assert!(markdown.contains("complete: true"));
    }

    #[test]
    fn foreign_completion_fields_are_refused_by_live_and_report_readers() {
        for disposition in ["completed", "interrupted"] {
            let dir = written_closure(disposition);
            let plan = read_plan(dir.path()).unwrap();
            let path = dir.path().join(format!(
                "trials/p/{}/rep-0/trial-0/trial.json",
                plan.task_ids[0],
            ));
            let original = std::fs::read(&path).unwrap();
            let mut document: Value = serde_json::from_slice(&original).unwrap();
            document["completion"]["foreign"] = serde_json::json!(true);
            let foreign = serde_json::to_vec(&document).unwrap();
            assert!(
                serde_json::from_slice::<
                    crate::execution::contracts::terminal_result::TerminalTrialRecord,
                >(&foreign)
                .is_err()
            );
            std::fs::write(&path, foreign).unwrap();
            assert!(read_run_dir(dir.path()).is_err());
            assert!(crate::runs::reporting::write_report(dir.path()).is_err());
            assert!(!dir.path().join("report.json").exists());
            std::fs::write(&path, original).unwrap();
            assert!(read_run_dir(dir.path()).is_ok());
        }
    }

    #[test]
    fn terminal_plan_reader_joins_raw_attempts_without_native_observations_or_task_name_paths() {
        let terminal = facts(CommandState::Exited { exit_code: 0 });
        let (root, trial) = written_attempt(Some(terminal.clone()));
        let run = read_run_dir(root.path()).unwrap();
        assert!(!run.plan.is_suite);
        let storage = &run.plan.task_ids[0];
        assert_eq!(run.plan.task_names[storage], "private/\u{03bb}");
        assert_ne!(storage, &run.plan.task_names[storage]);
        let rep = &run.profiles["p"].tasks[0].repetitions[0];
        assert_eq!(rep.external_terminal.as_ref(), Some(&terminal));
        assert_eq!(rep.stop, None);
        assert_eq!(rep.counters, None);
        assert_eq!(rep.reward, None);
        let raw: Value =
            serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
        for field in ["stop", "counters", "ledger", "trajectory"] {
            assert_eq!(raw.get(field), Some(&Value::Null));
        }
        crate::runs::reporting::write_report(root.path()).unwrap();
        let bytes = std::fs::read(root.path().join("report.json")).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("private/\u{03bb}"));
        let report: Value = serde_json::from_slice(&bytes).unwrap();
        let profiles = report["profiles"].as_object().expect("profile object");
        assert_eq!(profiles.len(), 1);
        let tasks = profiles["p"]["tasks"].as_array().expect("task rows");
        assert_eq!(tasks.len(), 1);
        let repetitions = tasks[0]["repetitions"].as_array().expect("repetition rows");
        assert_eq!(repetitions.len(), 1);
        let rep = repetitions[0].as_object().expect("repetition object");
        assert_eq!(
            rep.get("classification").and_then(Value::as_str),
            Some("unscored")
        );
        assert_eq!(
            rep.get("reason").and_then(Value::as_str),
            Some("no_verifier_input")
        );
        for field in ["stop", "model_calls", "format_errors", "reward"] {
            assert!(rep.get(field).is_none(), "{field}");
        }
        let caveats = report["caveats"].as_array().unwrap();
        assert!(caveats.iter().any(|value| {
            value
                .as_str()
                .unwrap()
                .contains("selected backend scripted")
        }));
        assert!(
            caveats
                .iter()
                .any(|value| value.as_str().unwrap().contains("model capture missing"))
        );
        assert!(!caveats.iter().any(|value| {
            value
                .as_str()
                .unwrap()
                .contains("under the aiperf aiperf-shell-v1 prompt")
        }));
    }

    #[test]
    fn terminal_plan_comparison_excludes_declared_models_profiles_keys_and_visibility_not_controls()
    {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        write_fixture(a.path(), "profile-a", "model-a", false, None, 7);
        write_fixture(b.path(), "profile-b", "model-b", true, None, 7);
        let av = read_plan(a.path()).unwrap();
        let bv = read_plan(b.path()).unwrap();
        assert_eq!(av.comparability, bv.comparability);
        assert_ne!(av.profile_ids, bv.profile_ids);
        assert!(crate::runs::reporting::check_comparability(&av, &bv, &[]).is_ok());
        assert_ne!(av.display_id(&av.task_ids[0]), "private/\u{03bb}");
        assert_eq!(bv.display_id(&bv.task_ids[0]), "private/\u{03bb}");
        let changed = tempfile::tempdir().unwrap();
        write_fixture(changed.path(), "profile-c", "model-c", false, None, 8);
        assert!(
            crate::runs::reporting::check_comparability(
                &av,
                &read_plan(changed.path()).unwrap(),
                &[]
            )
            .is_err()
        );
        let x = tempfile::tempdir().unwrap();
        let y = tempfile::tempdir().unwrap();
        write_fixture(
            x.path(),
            "profile-a",
            "model-a",
            false,
            Some(ArtifactDigest::from_bytes(b"scope-x")),
            7,
        );
        write_fixture(
            y.path(),
            "profile-b",
            "model-b",
            false,
            Some(ArtifactDigest::from_bytes(b"scope-y")),
            7,
        );
        assert!(
            crate::runs::reporting::check_comparability(
                &read_plan(x.path()).unwrap(),
                &read_plan(y.path()).unwrap(),
                &[]
            )
            .is_err()
        );
    }

    #[test]
    fn terminal_plan_reader_rejects_original_byte_duplicates_and_foreign_suite_ownership() {
        let root = tempfile::tempdir().unwrap();
        write_fixture(root.path(), "p", "model", false, None, 7);
        let path = root.path().join("plan.json");
        let bytes = std::fs::read(&path).unwrap();
        let original = String::from_utf8(bytes.clone()).unwrap();
        for duplicate in [
            original.replacen('{', "{\"schema\":\"duplicate\",", 1),
            original.replacen("\"source\": {", "\"source\": {\"name\":\"duplicate\",", 1),
        ] {
            assert_ne!(duplicate, original);
            std::fs::write(&path, duplicate).unwrap();
            assert!(read_plan(root.path()).is_err());
        }
        std::fs::write(&path, bytes).unwrap();
        assert!(read_run_dir_accepted(root.path(), &BTreeMap::new(), None).is_err());
        for name in ["results.jsonl", "journal.jsonl", "eligibility.json"] {
            let root = tempfile::tempdir().unwrap();
            write_fixture(root.path(), "p", "model", false, None, 7);
            std::fs::write(root.path().join(name), b"").unwrap();
            assert!(read_run_dir(root.path()).is_err());
        }
    }

    #[test]
    fn terminal_plan_refuses_native_observations_even_without_terminal_field() {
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
            let (root, trial) = written_attempt(None);
            assert!(read_run_dir(root.path()).is_ok());
            let path = trial.join("trial.json");
            let mut document: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            assert!(document.get("external_terminal").is_none());
            document[field] = value;
            std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
            assert!(read_run_dir(root.path()).is_err(), "{field}");
        }
    }

    #[test]
    fn terminal_plan_comparison_output_retains_each_arms_runtime_capture_and_enforcement_qualification()
     {
        let (a, _) = written_attempt(Some(facts(CommandState::Exited { exit_code: 0 })));
        let (b, _) = written_attempt(Some(facts(CommandState::Exited { exit_code: 0 })));
        let output = crate::runs::reporting::compare_runs(&crate::runs::reporting::CompareArgs {
            dir_a: a.path().to_owned(),
            dir_b: Some(b.path().to_owned()),
            profile_a: None,
            profile_b: None,
            tolerance: None,
            allow_diff: Vec::new(),
        })
        .unwrap();
        for arm in ["A", "B"] {
            for expected in [
                "selected backend scripted",
                "model capture missing",
                "resource-enforcement and image-platform observations unrecorded",
            ] {
                assert!(
                    output
                        .caveats
                        .iter()
                        .any(|caveat| caveat.starts_with(&format!("arm {arm}:"))
                            && caveat.contains(expected)),
                    "{arm}: {expected}"
                );
            }
        }
    }

    #[test]
    fn terminal_plan_refuses_duplicate_reserved_observations_and_foreign_initial_coordinates() {
        let (root, trial) = written_attempt(None);
        let path = trial.join("trial.json");
        let original = std::fs::read_to_string(&path).unwrap();
        let duplicate = original.replacen('{', "{\"ledger\":true,", 1);
        assert_ne!(duplicate, original);
        let collapsed: Value = serde_json::from_str(&duplicate).unwrap();
        assert!(collapsed["ledger"].is_null());
        std::fs::write(&path, duplicate).unwrap();
        assert!(read_run_dir(root.path()).is_err());
        for repetition in [false, true] {
            let (root, trial) = written_attempt(Some(facts(CommandState::Exited { exit_code: 0 })));
            let mut document: Value =
                serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
            let target = if repetition {
                document["repetition_index"] = 1.into();
                trial
                    .parent()
                    .unwrap()
                    .with_file_name("rep-1")
                    .join("trial-0")
            } else {
                trial.with_file_name("trial-1")
            };
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::rename(&trial, &target).unwrap();
            std::fs::write(
                target.join("trial.json"),
                serde_json::to_vec(&document).unwrap(),
            )
            .unwrap();
            assert!(read_run_dir(root.path()).is_err());
        }
    }
}
