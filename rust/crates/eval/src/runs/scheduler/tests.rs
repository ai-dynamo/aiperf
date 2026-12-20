// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite fault matrix through [`FakeContainerRuntime`]: the real scheduler, journal, trial lifecycle and
//! environment factory over the in-memory provider, with a scripted agent
//! (bash commands, no model). Every assertion reads the raw run directory.
//! Scripted sessions have no native records/trajectory; raw fault labels also
//! include `reconciliation_mismatch`. Real-client capture pins live in child modules.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_workloads::agent::admission::AdmissionPolicy;
use serde_json::Value;

use super::driver::EvalRunHooks;
use super::plan::repetition_order;
use super::trial_worker::{
    DriverSelection, ProviderSelection, SessionExecutionForProbe, SessionFactoryForProbe,
};
#[path = "../../../tests/runs/support/scripted_driver.rs"]
mod scripted_driver_fixture;
use super::*;
use crate::execution::task::harbor::TaskManifest;
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::policy::PhaseNetwork;
use crate::model::wire::policy::VerifierEgress;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal::read_journal;
use crate::runs::trial::fake::{FakeContainerState, FakeFault, FakeOperation, FakeScript};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use scripted_driver_fixture::ScriptedSessions;

#[path = "../../../tests/runs/support/suite_fixture.rs"]
mod suite_fixture;
use suite_fixture::*;

#[path = "../../../tests/runs/support/suite_services.rs"]
mod suite_services;
use suite_services::*;

fn services(
    state: &Arc<FakeContainerState>,
    sessions: &Arc<ScriptedSessions>,
    hooks: EvalRunHooks,
    policy: AdmissionPolicy,
) -> EvalRunServices {
    services_with_clock(
        state,
        sessions,
        hooks,
        policy,
        crate::runs::scheduler::fixture_clock::FixtureClock::new(),
    )
}

#[cfg(unix)]
mod program_parent_cancellation;
#[cfg(unix)]
mod program_recovery;
mod provision_diagnostic;
use aiperf_test_support::scratch;
mod task_runtime;

/// The suite's strict plan reader (the `--web` resume/regrade routes and every
/// non-Unix resume read the plan here) routes first, so a `plan.json` that is
/// not JSON, has the wrong shape, or names a foreign schema gets the
/// classifier's diagnostic naming what it found, not a tag-less sentence.
#[test]
fn the_suite_plan_reader_reports_the_routing_refusal_it_found() {
    for bytes in [
        b"{not json".as_slice(),
        b"[]".as_slice(),
        br#"{"schema":"aiperf.eval/99","kind":"scheduled"}"#.as_slice(),
    ] {
        let expected = crate::runs::run_plan::classification::classify_plan(bytes)
            .unwrap_err()
            .to_string();
        let Err(error) = eval_run_plan_digest(bytes) else {
            panic!(
                "expected a plan refusal for {}",
                String::from_utf8_lossy(bytes)
            );
        };
        assert_eq!(error.to_string(), expected);
    }
    // A routed single-trial plan keeps the scheduled-only refusal.
    let direct = eval_run_plan_digest(br#"{"schema":"aiperf.eval/1"}"#);
    let Err(EvalRunError::Plan(message)) = direct else {
        panic!("a direct plan is not a suite plan");
    };
    assert!(
        message.contains("only scheduled suite runs are supported"),
        "{message}"
    );
    // A routed scheduled plan that fails strict decode keeps its own refusal.
    let incomplete = eval_run_plan_digest(br#"{"schema":"aiperf.eval/1","kind":"scheduled"}"#);
    let Err(EvalRunError::Plan(message)) = incomplete else {
        panic!("an incomplete scheduled plan is refused");
    };
    assert_eq!(message, "plan.json is not a valid eval run plan");
}

#[test]
fn journal_inventory_rejects_gaps_aliases_and_nonfiles() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        journal_paths(dir.path()),
        Err(EvalRunError::Journal(JournalError::Io { source, .. }))
            if source.kind() == std::io::ErrorKind::NotFound
    ));
    for generation in 0..=10 {
        let name = if generation == 0 {
            "journal.jsonl".into()
        } else {
            format!("journal.{generation}.jsonl")
        };
        std::fs::write(dir.path().join(name), []).unwrap();
    }
    let paths = journal_paths(dir.path()).unwrap();
    assert_eq!(paths.len(), 11);
    assert_eq!(paths[10], dir.path().join("journal.10.jsonl"));
    std::fs::write(dir.path().join("journal.1.jsonl.bak"), []).unwrap();
    std::fs::write(dir.path().join("journal.bad.jsonl"), []).unwrap();
    assert_eq!(journal_paths(dir.path()).unwrap(), paths);
    for generation in [0, 1, 9] {
        let path = &paths[generation];
        std::fs::remove_file(path).unwrap();
        assert!(journal_paths(dir.path()).is_err());
        std::fs::write(path, []).unwrap();
    }
    for name in [
        "journal.0.jsonl",
        "journal.01.jsonl",
        "journal.+1.jsonl",
        "journal.-1.jsonl",
        "journal.4294967296.jsonl",
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, []).unwrap();
        assert!(journal_paths(dir.path()).is_err(), "{name}");
        std::fs::remove_file(path).unwrap();
    }
    std::fs::remove_file(&paths[1]).unwrap();
    std::fs::create_dir(&paths[1]).unwrap();
    assert!(journal_paths(dir.path()).is_err());
    std::fs::remove_dir(&paths[1]).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&paths[0], &paths[1]).unwrap();
        assert!(journal_paths(dir.path()).is_err());
    }
}

const WRONG: &str = "write answer.txt 0";

/// A provider agent (`agent.provider: claude-code`) plans through the suite
/// without a native preset: its comparability identity is the provider argv
/// digest, not `resolve_agent_spec`, which fails with "has no native preset".
#[test]
fn a_provider_agent_plans_through_the_suite_without_a_native_preset() {
    let mut wire = serde_json::to_value(config(&["a"], &["p"], serde_json::json!({}))).unwrap();
    wire["agent"] = serde_json::json!({
        "kind": "external",
        "provider": "claude-code",
        "limits": { "wall_time_seconds": 240.0 }
    });
    let config: EvalRunConfig = serde_json::from_value(wire).unwrap();
    config.validate().expect("a provider config validates");
    let fixture = Fixture::new(config);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    assert_eq!(plan.agent_definition_digest.len(), 64);
    // Provider identity binds runtime argv, setup scripts and requested version.
    assert_eq!(
        plan.agent_definition_digest,
        crate::runs::external_agent::run::provider_definition_digest(&fixture.config).unwrap()
    );
    for provider in [
        crate::capture::run_config::ExternalAgentProvider::ClaudeCode,
        crate::capture::run_config::ExternalAgentProvider::Codex,
        crate::capture::run_config::ExternalAgentProvider::Pi,
    ] {
        let mut arm = fixture.config.clone();
        arm.agent.provider = Some(provider);
        if provider == crate::capture::run_config::ExternalAgentProvider::Pi {
            // Pi's custom endpoint requires an API-key reference (Harbor);
            // only the variable name enters the identity.
            arm.endpoint_profiles.get_mut("p").unwrap().api_key_env =
                Some("SUITE_UNIT_PI_KEY".to_owned());
        }
        let digest = crate::runs::external_agent::run::provider_definition_digest(&arm).unwrap();
        arm.endpoint_profiles.get_mut("p").unwrap().urls[0] = "http://127.0.0.1:8001/v1".to_owned();
        assert_eq!(
            digest,
            crate::runs::external_agent::run::provider_definition_digest(&arm).unwrap(),
            "{provider:?}: the endpoint is the A/B variable"
        );
    }
    let mut pinned = fixture.config.clone();
    pinned.agent.version = Some("2.1.0".to_owned());
    assert_ne!(
        plan.agent_definition_digest,
        crate::runs::external_agent::run::provider_definition_digest(&pinned).unwrap()
    );
}

#[derive(Default)]
struct ProgressRecorder {
    records: std::sync::Mutex<Vec<(u64, EvalJournalEvent)>>,
    live_dir: Option<PathBuf>,
    replayed_snapshot: std::sync::Mutex<Option<progress::ProgressSnapshot>>,
    current_state: std::sync::Mutex<Option<progress::ProgressState>>,
}

impl super::progress::EvalRunProgress for ProgressRecorder {
    fn replay(
        &self,
        trials: &[crate::model::wire::trial::identity::RepetitionKey],
        _concurrency: usize,
        history: &[Vec<journal::EvalJournalRecord>],
        records: &[journal::EvalJournalRecord],
    ) {
        let mut state = progress::ProgressState::new(trials);
        for generation in history
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(records))
        {
            for record in generation {
                state.apply(&record.event).unwrap();
            }
        }
        *self.replayed_snapshot.lock().unwrap() = Some(state.snapshot());
        *self.current_state.lock().unwrap() = Some(state);
        self.records.lock().unwrap().extend(
            records
                .iter()
                .map(|record| (record.seq, record.event.clone())),
        );
    }

    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        if let Some(dir) = &self.live_dir {
            // Notification follows the batch sync: this record is durable at
            // its dense position (later records of the same batch may be
            // durable alongside it).
            let durable = read_journal(&dir.join("journal.jsonl")).unwrap();
            assert_eq!(
                durable.get(seq as usize).map(|record| &record.event),
                Some(&event),
                "record {seq} durable before observed"
            );
            let status = super::progress::read_status(dir).unwrap();
            if matches!(event, EvalJournalEvent::TrialStarted { .. }) {
                assert!(status.progress.active_trials > 0);
                assert_eq!(status.progress.counts.infrastructure_failed, 0);
            }
        }
        self.current_state
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .apply(&event)
            .unwrap();
        self.records.lock().unwrap().push((seq, event));
    }
}

#[tokio::test]
async fn shortcut_artifact_mismatch_refuses_before_directory_or_provider_calls() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("shortcut-invalid");
    let state = FakeContainerState::new(FakeScript::default());
    let services = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    let artifacts = EvalRunArtifacts {
        request_source_json: Some(b"opaque request".to_vec()),
        config_yaml: serde_yaml::to_string(&plan.config).unwrap().into_bytes(),
        dataset_lock_json: b"{}".to_vec(),
        preflight: None,
        eligibility: None,
    };
    let result = local(run_eval_run_with_artifacts(
        &run_dir, plan, tasks, services, artifacts,
    ))
    .await;
    assert!(matches!(result, Err(EvalRunError::Plan(_))));
    assert!(!run_dir.exists());
    assert!(state.log().is_empty());
}

#[tokio::test]
async fn progress_observer_matches_durable_fake_suite_journal_and_live_status() {
    let fixture = Fixture::new(config(
        &["a", "b", "c"],
        &["p"],
        serde_json::json!({ "concurrency": { "trials": 1 } }),
    ));
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("progress");
    let observer = Arc::new(ProgressRecorder {
        live_dir: Some(run_dir.clone()),
        ..ProgressRecorder::default()
    });
    let state = FakeContainerState::new(FakeScript::default());
    let mut services = services(
        &state,
        &sessions(&[("a", GOLD), ("b", GOLD), ("c", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    services.progress = Some(observer.clone());
    local(run_eval_run(&run_dir, plan, tasks, services))
        .await
        .unwrap();
    let records = read_journal(&run_dir.join("journal.jsonl")).unwrap();
    assert_eq!(
        *observer.records.lock().unwrap(),
        records
            .iter()
            .map(|record| (record.seq, record.event.clone()))
            .collect::<Vec<_>>()
    );
    let status = super::progress::read_status(&run_dir).unwrap();
    assert_eq!(status.progress.finished_repetitions, 3);
    assert_eq!(status.progress.pending_repetitions, 0);
    assert_eq!(status.progress.active_trials, 0);
    assert_eq!(status.progress.counts.passed, 3);
    assert_eq!(status.progress.complete, Some(true));
}

#[tokio::test]
async fn progress_disabled_and_enabled_have_identical_journal_bytes() {
    use sha2::{Digest as _, Sha256};
    let fixture = Fixture::new(config(
        &["a"],
        &["p"],
        serde_json::json!({ "concurrency": { "trials": 1 } }),
    ));
    let plan = fixture.plan(&fixture.tasks());
    let mut digests = Vec::new();
    for enabled in [false, true] {
        let dir = fixture.run_dir(if enabled { "enabled" } else { "disabled" });
        let state = FakeContainerState::new(FakeScript::default());
        let mut services = services(
            &state,
            &sessions(&[("a", GOLD)]),
            EvalRunHooks::default(),
            policy(),
        );
        services.clock = Rc::new(aiperf_core::clock::SimClock::new());
        if enabled {
            services.progress = Some(Arc::new(ProgressRecorder::default()));
        }
        local(run_eval_run(&dir, plan.clone(), fixture.tasks(), services))
            .await
            .unwrap();
        digests.push(Sha256::digest(
            std::fs::read(dir.join("journal.jsonl")).unwrap(),
        ));
    }
    assert_eq!(
        digests[0], digests[1],
        "observation must not change journal bytes (clock-read purity is structural, not inferred here)"
    );
}

#[tokio::test]
async fn config_path_run_publishes_eval_yaml_and_large_dataset_lock() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let crate::runs::scheduler::run_config::DatasetConfig::Harbor {
        lock: lock_path, ..
    } = &fixture.config.dataset
    else {
        panic!("Harbor dataset");
    };
    let mut raw_lock = vec![b' '; 16 * 1024 * 1024 + 1];
    raw_lock.extend_from_slice(&std::fs::read(lock_path).unwrap());
    std::fs::write(lock_path, &raw_lock).unwrap();
    let plan = fixture.plan(&fixture.tasks());
    let run_dir = fixture.run_dir("run");
    local(run_eval_run(
        &run_dir,
        plan.clone(),
        fixture.tasks(),
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions(&[("a", GOLD)]),
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .unwrap();
    // The stored config normalizes to the plan's config exactly.
    let stored: EvalRunConfig =
        serde_yaml::from_slice(&std::fs::read(run_dir.join("eval.yaml")).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(&stored).unwrap(),
        serde_json::to_value(&plan.config).unwrap()
    );
    // Publication retains every byte, including valid JSON whitespace past
    // 16 MiB, and the same canonical lock identity.
    assert_eq!(
        std::fs::read(run_dir.join("dataset.lock.json")).unwrap(),
        raw_lock
    );
    let lock = crate::model::wire::import::HarborDatasetLockV1::from_json_bytes(
        &std::fs::read(run_dir.join("dataset.lock.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(lock.digest_sha256(), plan.lock_sha256);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        assert_eq!(
            std::fs::metadata(&run_dir).unwrap().permissions().mode() & 0o777,
            0o700,
            "a run directory carrying its config is owner-private"
        );
    }
}

#[tokio::test]
async fn progress_status_tolerates_only_partial_tail_without_writing_or_scoring_interrupted_work() {
    let fixture = Fixture::new(config(
        &["a", "b"],
        &["p"],
        serde_json::json!({ "concurrency": { "trials": 1 } }),
    ));
    let dir = fixture.run_dir("partial");
    let state = FakeContainerState::new(FakeScript::default());
    let services = services(
        &state,
        &sessions(&[("a", GOLD), ("b", GOLD)]),
        EvalRunHooks {
            crash_after_record: Some(1),
            ..EvalRunHooks::default()
        },
        policy(),
    );
    assert!(matches!(
        local(run_eval_run(
            &dir,
            fixture.plan(&fixture.tasks()),
            fixture.tasks(),
            services
        ))
        .await,
        Err(EvalRunError::InjectedCrash)
    ));
    let path = dir.join("journal.jsonl");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(br#"{"seq":2,"secret_canary":"never_print"#);
    std::fs::write(&path, &bytes).unwrap();
    let status = super::progress::read_status(&dir).unwrap();
    assert!(status.ignored_partial_tail);
    assert_eq!(status.progress.pending_repetitions, 1);
    assert_eq!(status.progress.active_trials, 1);
    assert_eq!(status.progress.counts.scored, 0);
    assert_eq!(status.progress.counts.infrastructure_failed, 0);
    assert_eq!(
        std::fs::read(&path).unwrap(),
        bytes,
        "status must not repair a journal"
    );
    bytes.push(b'\n');
    std::fs::write(&path, &bytes).unwrap();
    let error = super::progress::read_status(&dir).unwrap_err().to_string();
    assert!(!error.contains("never_print"));
    assert!(!dir.join("report.json").exists());
    assert!(!dir.join("results.jsonl").exists());
}

/// A plan fault must name the plan, not the journal, and a plan whose embedded
/// configuration no longer validates must not echo that configuration
/// diagnostic (it can carry an endpoint-profile id).
#[test]
fn status_names_a_plan_fault_instead_of_a_journal_fault() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let valid = serde_json::to_vec(&plan).unwrap();

    // A missing plan must stay an I/O fault, not collapse into the journal arm.
    let empty = tempfile::tempdir().unwrap();
    let message = super::progress::read_status(empty.path())
        .unwrap_err()
        .to_string();
    assert!(message.contains("plan.json"), "{message}");
    assert!(!message.contains("journal"), "{message}");
    assert!(
        !message.contains(&empty.path().display().to_string()),
        "{message}"
    );
    // The reader's own reason must survive the I/O arm. Without this pin the
    // arm can be deleted and the wildcard fallback — content-identical —
    // satisfies every assertion above. Only the platform-neutral distinction
    // is asserted; the OS wording itself is deliberately not pinned.
    assert_ne!(
        message, "plan.json: cannot read eval run plan",
        "must keep the reader's reason"
    );
    let reason = message.strip_prefix("plan.json: ").unwrap_or_default();
    assert!(
        !reason.is_empty(),
        "the plan label must carry the reader's reason: {message}"
    );

    // A well-formed document with a non-scheduled kind reaches the shape arm.
    let unscheduled = tempfile::tempdir().unwrap();
    let mut single = plan.clone();
    single.kind = "single_trial".to_owned();
    std::fs::write(
        unscheduled.path().join("plan.json"),
        serde_json::to_vec(&single).unwrap(),
    )
    .unwrap();
    let message = super::progress::read_status(unscheduled.path())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("plan.json carries schema \"aiperf.eval/1\" with kind \"single_trial\""),
        "{message}"
    );
    assert!(!message.contains("journal"), "{message}");

    // Plan-derived trial identities fail before a journal is considered too.
    // Remove timing facets bound to the original task list so this fixture
    // reaches schedule derivation rather than the earlier plan-shape guard.
    let invalid_order = tempfile::tempdir().unwrap();
    let mut repeated = plan.clone();
    repeated.tasks.push(repeated.tasks[0].clone());
    repeated.eligibility_task_timing = None;
    repeated.eligibility_program_timing = None;
    std::fs::write(
        invalid_order.path().join("plan.json"),
        serde_json::to_vec(&repeated).unwrap(),
    )
    .unwrap();
    let message = super::progress::read_status(invalid_order.path())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("plan.json: cannot derive the trial schedule"),
        "{message}"
    );
    assert!(!message.contains("journal"), "{message}");

    // Bytes that do not parse: the fixed plan-shape sentence names plan.json.
    let corrupt = tempfile::tempdir().unwrap();
    std::fs::write(corrupt.path().join("plan.json"), b"{not json").unwrap();
    let message = super::progress::read_status(corrupt.path())
        .unwrap_err()
        .to_string();
    assert!(message.contains("plan.json"), "{message}");
    assert!(!message.contains("journal"), "{message}");

    // A plan whose embedded configuration no longer validates is a plan fault,
    // and the configuration detail (here an unsafe profile id) is not echoed.
    let invalid = tempfile::tempdir().unwrap();
    let mut document = serde_json::to_value(&plan).unwrap();
    let profiles = document["config"]["endpoint_profiles"]
        .as_object_mut()
        .unwrap();
    let existing = profiles.get("p").cloned().unwrap();
    profiles.insert("../leaked-profile".to_owned(), existing);
    std::fs::write(
        invalid.path().join("plan.json"),
        serde_json::to_vec(&document).unwrap(),
    )
    .unwrap();
    let message = super::progress::read_status(invalid.path())
        .unwrap_err()
        .to_string();
    assert!(message.contains("plan.json"), "{message}");
    assert!(!message.contains("journal"), "{message}");
    assert!(!message.contains("leaked-profile"), "{message}");

    // Control: a valid plan with no journal is a journal fault, not a plan one.
    let no_journal = tempfile::tempdir().unwrap();
    std::fs::write(no_journal.path().join("plan.json"), &valid).unwrap();
    let message = super::progress::read_status(no_journal.path())
        .unwrap_err()
        .to_string();
    assert!(message.contains("journal"), "{message}");
    assert!(!message.contains("plan.json"), "{message}");
}

#[tokio::test]
async fn progress_regrade_preserves_untouched_prior_finals_in_status_and_observer() {
    let fixture = Fixture::new(config(
        &["alpha", "beta"],
        &["p"],
        serde_json::json!({ "concurrency": { "trials": 1 } }),
    ));
    let dir = fixture.run_dir("regrade-progress");
    let sessions = sessions(&[("alpha", GOLD), ("beta", GOLD)]);
    local(run_eval_run(
        &dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .unwrap();
    let path = dir.join("journal.jsonl");
    let mut records = read_journal(&path).unwrap();
    let mut untouched = None;
    for record in &mut records {
        match &mut record.event {
            EvalJournalEvent::TrialFinished {
                key,
                classification,
                reward,
                frozen_patch,
                ..
            } if key.repetition.task_id == "alpha" => {
                *classification = TrialClassification::InfrastructureFailed {
                    cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                    trials: 1,
                };
                *reward = None;
                // The trial never froze a patch, so it retains no replayable
                // input: a regrade leaves its recorded terminal untouched.
                *frozen_patch = false;
                untouched = Some(key.directory());
            }
            EvalJournalEvent::Closed { complete } => *complete = false,
            _ => {}
        }
    }
    let bytes: Vec<u8> = records
        .iter()
        .flat_map(|record| {
            let mut bytes = serde_json::to_vec(record).unwrap();
            bytes.push(b'\n');
            bytes
        })
        .collect();
    std::fs::write(&path, bytes).unwrap();
    // The trial retains no replayable input: its document no longer pins the
    // image the captured inputs were bound to, so a regrade has nothing to
    // re-verify. The verification record stays intact, so custody is proved.
    let untouched = untouched.expect("alpha has a finished terminal");
    let document_path = dir.join(untouched.as_str()).join("trial.json");
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(&document_path).unwrap()).unwrap();
    document["image_id"] = Value::Null;
    std::fs::write(
        &document_path,
        serde_json::to_vec_pretty(&document).unwrap(),
    )
    .unwrap();
    let observer = Arc::new(ProgressRecorder::default());
    let mut observed = services(
        &FakeContainerState::new(FakeScript::default()),
        &sessions,
        EvalRunHooks::default(),
        policy(),
    );
    observed.progress = Some(observer.clone());
    local(regrade_eval_run(
        &RunDirLock::acquire(&dir).unwrap(),
        fixture.tasks(),
        observed,
    ))
    .await
    .unwrap();
    let replayed = observer.replayed_snapshot.lock().unwrap().clone().unwrap();
    assert_eq!(replayed.counts.infrastructure_failed, 1);
    assert_eq!(replayed.counts.scored, 1);
    let status = progress::read_status(&dir).unwrap();
    assert_eq!(status.generation, 1);
    assert_eq!(status.progress.counts.infrastructure_failed, 1);
    assert_eq!(status.progress.counts.scored, 1);
    assert_eq!(status.progress.counts.not_run, 0);
    assert_eq!(status.progress.finished_repetitions, 2);
    let regraded = read_journal(&dir.join("journal.1.jsonl")).unwrap();
    let started = |task: &str| {
        regraded.iter().any(|record| {
            matches!(&record.event, EvalJournalEvent::TrialStarted { key, .. } if key.repetition.task_id == task)
        })
    };
    assert!(
        !started("alpha"),
        "a final with no retained inputs is left untouched"
    );
    assert!(
        started("beta"),
        "the regrade still re-verifies the replayable final"
    );
    // results.jsonl is rebuilt from the journal on every run and regrade, so
    // assert the row's typed content rather than its bytes: alpha keeps the
    // classification the journal records and is never promoted into a score.
    let rows = results(&dir);
    let alpha = rows
        .iter()
        .find(|row| row["task_id"] == "alpha")
        .expect("alpha has a results row");
    assert_eq!(
        alpha["classification"],
        serde_json::json!({
            "kind": "infrastructure_failed",
            "cause": "container_lost",
            "trials": 1
        }),
        "the untouched final keeps its typed classification"
    );
    assert_eq!(alpha["reward"], Value::Null, "never promoted into a score");
}

struct ProgressReleaseOnAbort {
    recorder: Arc<ProgressRecorder>,
    provider: Arc<FakeContainerState>,
}

impl progress::EvalRunProgress for ProgressReleaseOnAbort {
    fn replay(
        &self,
        trials: &[crate::model::wire::trial::identity::RepetitionKey],
        concurrency: usize,
        history: &[Vec<journal::EvalJournalRecord>],
        records: &[journal::EvalJournalRecord],
    ) {
        progress::EvalRunProgress::replay(
            self.recorder.as_ref(),
            trials,
            concurrency,
            history,
            records,
        );
    }
    fn appended(&self, seq: u64, event: EvalJournalEvent) {
        let aborted = matches!(event, EvalJournalEvent::ProfileAborted { .. });
        progress::EvalRunProgress::appended(self.recorder.as_ref(), seq, event);
        if aborted {
            self.provider.release_blocked();
        }
    }
}

#[tokio::test]
async fn progress_closed_counts_equal_authority_across_retry_abort_resume_and_regrade() {
    for scenario in ["plain", "retry", "abort", "crash-abort"] {
        let mut config = config(
            &["alpha", "beta"],
            &["p"],
            serde_json::json!({ "retry": { "max_trials": 2 }, "concurrency": { "trials": if scenario == "crash-abort" { 2 } else { 1 } } }),
        );
        if scenario == "crash-abort" {
            config.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
        }
        let fixture = Fixture::new(config);
        let plan = fixture.plan(&fixture.tasks());
        let (order, _) = trial_keys(&plan).unwrap();
        let first = order[0].task_id.clone();
        let other = order[1].task_id.clone();
        let mut scripted = ScriptedSessions::default();
        for name in [&first, &other] {
            scripted
                .commands
                .insert(name.clone(), vec![GOLD.to_owned()]);
        }
        if scenario.contains("abort") {
            scripted.stops.insert(
                first.clone(),
                AgentStopReason::ProviderFailed {
                    class: ProviderFailureClass::Auth,
                },
            );
        }
        let scripted = Arc::new(scripted);
        let state = FakeContainerState::new(FakeScript {
            faults: if scenario == "retry" {
                vec![FakeFault {
                    task: first.clone(),
                    op: FakeOperation::Create,
                    times: 1,
                }]
            } else {
                Vec::new()
            },
            blocked_tasks: if scenario == "crash-abort" {
                vec![other.clone()]
            } else {
                Vec::new()
            },
            ..FakeScript::default()
        });
        let recorder = Arc::new(ProgressRecorder::default());
        let dir = fixture.run_dir(scenario);
        let hooks = EvalRunHooks {
            crash_after_record: (scenario == "crash-abort").then_some(4),
            ..EvalRunHooks::default()
        };
        let mut observed = services(&state, &scripted, hooks, policy());
        observed.progress = Some(Arc::new(ProgressReleaseOnAbort {
            recorder: recorder.clone(),
            provider: state.clone(),
        }));
        let result = local(run_eval_run(&dir, plan, fixture.tasks(), observed)).await;
        let outcome = if scenario == "crash-abort" {
            assert!(matches!(result, Err(EvalRunError::InjectedCrash)));
            assert!(matches!(
                read_journal(&dir.join("journal.jsonl"))
                    .unwrap()
                    .last()
                    .unwrap()
                    .event,
                EvalJournalEvent::ProfileAborted { .. }
            ));
            // The owner outlives the pass's future, so it is bound here rather
            // than inside the block that produces the future.
            let owner = RunDirLock::acquire(&dir).unwrap();
            local({
                let mut observed = services(
                    &FakeContainerState::new(FakeScript::default()),
                    &scripted,
                    EvalRunHooks::default(),
                    policy(),
                );
                observed.progress = Some(recorder.clone());
                resume_eval_run(&owner, fixture.tasks(), observed)
            })
            .await
            .unwrap()
        } else {
            result.unwrap()
        };
        assert_eq!(
            progress::read_status(&dir).unwrap().progress.counts,
            outcome.counts,
            "{scenario}"
        );
        assert_eq!(
            recorder
                .current_state
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .snapshot()
                .counts,
            outcome.counts,
            "observer {scenario}"
        );
        if scenario == "abort" {
            assert_eq!(outcome.counts.not_run, 1);
            let mut observed = services(
                &FakeContainerState::new(FakeScript::default()),
                &scripted,
                EvalRunHooks::default(),
                policy(),
            );
            observed.progress = Some(recorder.clone());
            let regraded = local(regrade_eval_run(
                &RunDirLock::acquire(&dir).unwrap(),
                fixture.tasks(),
                observed,
            ))
            .await
            .unwrap();
            assert_eq!(
                recorder
                    .replayed_snapshot
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .pending_repetitions,
                0
            );
            assert_eq!(
                recorder
                    .replayed_snapshot
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .counts
                    .not_run,
                1
            );
            assert_eq!(
                progress::read_status(&dir).unwrap().progress.counts,
                regraded.counts
            );
            assert_eq!(
                recorder
                    .current_state
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .snapshot()
                    .counts,
                regraded.counts
            );
        }
    }
}

#[test]
fn repeated_member_names_plan_distinct_execution_ids() {
    // A selection may repeat an authored member name; the plan keys runtime
    // maps by the ordinal-qualified execution id while planned members keep
    // their authored names and original ordinals.
    let first = task("dup");
    let mut second = task("dup");
    second.manifest.ordinal = 1;
    let configured = config(&["dup", "other"], &["p"], serde_json::json!({}));
    let plan = plan_document(configured, &[&first, &second]).unwrap();
    assert_eq!(
        plan.tasks
            .iter()
            .map(|planned| (planned.name.as_str(), planned.ordinal))
            .collect::<Vec<_>>(),
        [("dup", 0), ("dup", 1)]
    );
    let environment = plan.environment.as_ref().expect("suite plan disclosure");
    let keys: Vec<&String> = environment.keys().collect();
    assert_eq!(keys, ["dup.00000000", "dup.00000001"]);
    let (order, _) = super::trial_keys(&plan).unwrap();
    let unique: std::collections::BTreeSet<_> = order.iter().collect();
    assert_eq!(unique.len(), order.len(), "trial keys never collapse");
    assert!(
        order
            .iter()
            .all(|key| key.task_id == "dup.00000000" || key.task_id == "dup.00000001")
    );
}

#[test]
fn unique_member_names_keep_bare_execution_ids() {
    let bound = task("a");
    let plan = plan_document(config(&["a"], &["p"], serde_json::json!({})), &[&bound]).unwrap();
    let environment = plan.environment.as_ref().expect("suite plan disclosure");
    assert!(environment.contains_key("a"));
    let (order, _) = super::trial_keys(&plan).unwrap();
    assert!(order.iter().all(|key| key.task_id == "a"));
}

#[test]
fn native_plan_records_default_physical_retry_policy() {
    let mut configured = config(&["a"], &["p"], serde_json::json!({}));
    configured.run = None;
    let bound = task("a");
    let plan = super::plan_document(configured, &[&bound]).unwrap();
    let value = serde_json::to_value(plan).unwrap();
    assert_eq!(
        value["config"]["run"]["retry"]["model_call_max_attempts"],
        3
    );
}

/// New plans resolve temperature zero once; archived plans rebind their
/// recorded spelling rather than passing through new-plan normalization.
#[test]
fn temperature_zero_planning_preserves_new_and_recorded_rebinding() {
    for schema in ["aiperf.eval/1", "aiperf.eval/2"] {
        let mut configured = config(&["a"], &["p"], serde_json::json!({}));
        configured.schema = schema.to_owned();
        let fixture = Fixture::new(configured);
        let tasks = fixture.tasks();
        let positive = fixture.plan(&tasks);
        let mut authored = fixture.config.clone();
        authored.agent.sampling.as_mut().unwrap().temperature = Some(-0.0);
        let negative = plan_document(authored, &[&tasks["a"]]).unwrap();
        assert_eq!(
            negative
                .config
                .agent
                .sampling
                .as_ref()
                .unwrap()
                .temperature
                .unwrap()
                .to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            negative.agent_definition_digest,
            positive.agent_definition_digest
        );
        assert_eq!(negative.comparability_key, positive.comparability_key);
        assert_eq!(
            negative.timing_comparability_key,
            positive.timing_comparability_key
        );
        assert_eq!(
            bound_digest(&negative, &tasks).unwrap(),
            negative.digest().unwrap()
        );

        for temperature in [None, Some(0.5)] {
            let mut other = fixture.config.clone();
            other.agent.sampling.as_mut().unwrap().temperature = temperature;
            let other = plan_document(other, &[&tasks["a"]]).unwrap();
            assert_eq!(
                other.config.agent.sampling.as_ref().unwrap().temperature,
                temperature
            );
            assert_ne!(other.comparability_key, positive.comparability_key);
        }

        // Build a plan recorded with an unnormalized `-0.0` temperature through
        // the producer recipe, not a new plan with a mutated configuration
        // and an inconsistent recorded identity.
        let mut recorded = positive.clone();
        recorded.config.agent.sampling.as_mut().unwrap().temperature = Some(-0.0);
        recorded.agent_definition_digest =
            agent_definition_digest(&recorded.config, &tasks["a"]).unwrap();
        let score = super::plan::comparability_key(
            &recorded.config,
            &recorded.lock_sha256,
            &recorded.selection_sha256,
            &recorded.agent_definition_digest,
            recorded.image_ledger_sha256.as_deref(),
            &recorded.aiperf,
        )
        .unwrap();
        recorded.comparability_key =
            super::plan::bind_runtime_key(&recorded.config, score, recorded.environment.as_ref())
                .unwrap();
        recorded.timing_comparability_key = super::plan::timing_comparability_key(
            &recorded.comparability_key,
            recorded.token_source.as_deref(),
        );
        let recorded: EvalRunPlanDocument =
            serde_json::from_slice(&serde_json::to_vec(&recorded).unwrap()).unwrap();
        assert_eq!(
            recorded
                .config
                .agent
                .sampling
                .as_ref()
                .unwrap()
                .temperature
                .unwrap()
                .to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_ne!(recorded.comparability_key, positive.comparability_key);
        assert_eq!(
            bound_digest(&recorded, &tasks).unwrap(),
            recorded.digest().unwrap()
        );
    }
}

/// Exercise the producer, raw run artifacts, reader and real comparison gate.
#[tokio::test(flavor = "current_thread")]
async fn scheduled_temperature_zero_pair_compares_without_a_waiver() {
    // A statistical verdict needs two independently scored repository clusters,
    // not just successful admission through the comparability gate.
    let fixture = Fixture::new(config(
        &["django__django-1", "sympy__sympy-1"],
        &["p"],
        serde_json::json!({}),
    ));
    let scripted = sessions(&[("django__django-1", GOLD), ("sympy__sympy-1", GOLD)]);
    let mut dirs = Vec::new();
    for (name, temperature) in [("negative", -0.0), ("positive", 0.0)] {
        let tasks = fixture.tasks();
        let mut configured = fixture.config.clone();
        configured.agent.sampling.as_mut().unwrap().temperature = Some(temperature);
        let ordered: Vec<_> = fixture.names.iter().map(|name| &tasks[name]).collect();
        let plan = plan_document(configured, &ordered).unwrap();
        let dir = fixture.run_dir(name);
        local(run_eval_run(
            &dir,
            plan,
            tasks,
            services(
                &FakeContainerState::new(FakeScript::default()),
                &scripted,
                EvalRunHooks::default(),
                policy(),
            ),
        ))
        .await
        .unwrap();
        let bytes = std::fs::read(dir.join("plan.json")).unwrap();
        let stored: EvalRunPlanDocument = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            stored
                .config
                .agent
                .sampling
                .as_ref()
                .unwrap()
                .temperature
                .unwrap()
                .to_bits(),
            0.0_f64.to_bits()
        );
        dirs.push(dir);
    }
    let compared = crate::runs::reporting::compare_runs(&crate::runs::reporting::CompareArgs {
        dir_a: dirs[0].clone(),
        dir_b: Some(dirs[1].clone()),
        profile_a: None,
        profile_b: None,
        tolerance: None,
        allow_diff: Vec::new(),
    })
    .unwrap();
    let raw: Value = serde_json::from_slice(&serde_json::to_vec(&compared).unwrap()).unwrap();
    assert_eq!(raw["comparability"]["status"], "matched");
    assert_eq!(raw["tasks_compared"], 2);
    assert_eq!(raw["verdict"], "within");
}

#[test]
fn comparability_uses_the_resolved_swe_trial_default_not_its_authoring_spelling() {
    let mut authored = config(&["a"], &["p"], serde_json::json!({}));
    let key = |config: &EvalRunConfig| {
        super::plan::comparability_key(config, "lock", "selection", "definition", None, "version")
            .unwrap()
    };
    let limited = key(&authored);
    authored.agent.limits.model_calls = None;
    authored.validate().unwrap();
    let omitted = key(&authored);
    assert_ne!(
        omitted, limited,
        "a tighter as-run cap must remain a different family"
    );
    authored.agent.limits.model_calls =
        Some(crate::runs::scheduler::run_config::HARBOR_DEFAULT_MODEL_CALLS);
    assert_eq!(
        key(&authored),
        omitted,
        "equivalent executed limits share a key"
    );
    authored.agent.limits.model_calls = Some(100);
    assert_ne!(
        key(&authored),
        omitted,
        "a full-50 cap is not silently upgraded"
    );
}

#[test]
fn score_key_binds_requested_child_limits_missing_from_authoring_limit_projection() {
    let mut wire = serde_json::to_value(config(&["a"], &["p"], serde_json::json!({}))).unwrap();
    wire["dataset"] = serde_json::json!({ "kind": "instruction", "instruction": "echo" });
    wire["agent"]["preset"] = serde_json::json!("echo");
    wire["agent"]["delegation"] = serde_json::json!({ "max_depth": 1, "max_live": 1, "max_total": 2, "child_model_calls": 1 });
    wire.as_object_mut().unwrap().remove("sandbox");
    wire.as_object_mut().unwrap().remove("run");
    let first: EvalRunConfig = serde_json::from_value(wire.clone()).unwrap();
    first.validate().unwrap();
    wire["agent"]["delegation"]["child_model_calls"] = serde_json::json!(2);
    let second: EvalRunConfig = serde_json::from_value(wire).unwrap();
    second.validate().unwrap();
    assert_eq!(
        serde_json::to_value(&first.agent.limits).unwrap(),
        serde_json::to_value(&second.agent.limits).unwrap()
    );
    let first_spec = crate::runs::run_plan::resolve_agent_spec(&first, "", None).unwrap();
    let second_spec = crate::runs::run_plan::resolve_agent_spec(&second, "", None).unwrap();
    assert_eq!(
        first_spec.definition_digest, second_spec.definition_digest,
        "child budgets are policy, not program bytes"
    );
    let key = |config: &EvalRunConfig| {
        super::plan::comparability_key(config, "lock", "selection", "same-program", None, "version")
            .unwrap()
    };
    assert_ne!(
        key(&first),
        key(&second),
        "requested child budgets must be bound even when authored root limit fields/program are identical"
    );
}

#[test]
fn image_default_workdirs_defer_to_attempt_time_observation() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let mut tasks = fixture.tasks();
    let task = tasks.get_mut("a").unwrap();
    task.manifest.workdir = String::new();
    task.image_workdir_pending = true;
    assert!(task.has_deferred_image_workdir());
    let ordered = tasks.values().collect::<Vec<_>>();
    let plan = plan_document(fixture.config.clone(), &ordered).expect("a deferred workdir plans");
    // The plan claims no workdir for the member, and planning never binds one:
    // each trial observes the exact provisioned image's WORKDIR instead.
    assert!(tasks["a"].manifest.workdir.is_empty());
    assert!(tasks["a"].image_workdir_pending);
    let planned = serde_json::to_value(&plan.tasks[0]).expect("planned task serializes");
    assert!(
        planned.get("workdir").is_none(),
        "a deferred workdir is absent from the plan, never fabricated: {planned}"
    );
}

#[tokio::test]
async fn deferred_image_workdir_is_observed_at_provision_and_recorded() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let mut tasks = fixture.tasks();
    {
        let task = tasks.get_mut("a").unwrap();
        task.manifest.workdir = String::new();
        task.image_workdir_pending = true;
    }
    let ordered = tasks.values().collect::<Vec<_>>();
    let plan = plan_document(fixture.config.clone(), &ordered).expect("a deferred workdir plans");
    let run_dir = fixture.run_dir("deferred-workdir");
    let state = FakeContainerState::new(FakeScript::default());
    let services = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    local(run_eval_run(&run_dir, plan, tasks, services))
        .await
        .unwrap();
    // The fake image configures no WORKDIR, so the image store's default is
    // what the provisioned image reports; the trial's record carries that
    // observation for report and replay.
    let document: serde_json::Value = serde_json::from_slice(
        &std::fs::read(run_dir.join("trials/p/a/rep-0/trial-0/trial.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(document["effective_workdir"], serde_json::json!("/testbed"));
    // The observation inspected the exact image the trial built, inside the
    // trial — nothing was built before planning.
    let log = state.log();
    let built = log
        .iter()
        .position(|entry| entry.starts_with("image_build:"))
        .expect("the trial built the image");
    let inspected = log
        .iter()
        .position(|entry| entry.starts_with("image_workdir:"))
        .expect("the provisioned image was inspected for its workdir");
    assert!(built < inspected, "{log:?}");
    // The image default is observed exactly twice — at provision and at the
    // shared verifier — and the document reuses the provision's recorded
    // observation: recording adds no third daemon inspection.
    assert_eq!(
        log.iter()
            .filter(|entry| entry.starts_with("image_workdir:"))
            .count(),
        2,
        "{log:?}"
    );
}

#[test]
fn verifier_version_is_recorded_in_new_suite_plans() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let plan = fixture.plan(&fixture.tasks());
    assert_eq!(
        plan.verifier_version.as_deref(),
        Some(crate::runs::trial::eligibility::VERIFIER_VERSION)
    );
    assert_eq!(
        serde_json::to_value(&plan).unwrap()["verifier_version"],
        crate::runs::trial::eligibility::VERIFIER_VERSION
    );
}

#[test]
fn metric_provenance_is_optional_and_timing_only_never_score_identity() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let mut plan = fixture.plan(&fixture.tasks());
    let score = plan.comparability_key.clone();
    // The adopted producer: a native suite plan records the
    // server-reported provenance and its valid timing facet, and the wire
    // carries both. Pre-adoption plans that lack the fields still read
    // through the reporting reader's serde(default) tolerance — the reader's
    // own tests pin that arm.
    let server = super::plan::timing_comparability_key(&score, Some("server_reported")).unwrap();
    assert_eq!(plan.token_source.as_deref(), Some("server_reported"));
    assert_eq!(
        plan.timing_comparability_key.as_deref(),
        Some(server.as_str())
    );
    assert_eq!(plan.validated_timing_key(), Some(server.as_str()));
    let wire = serde_json::to_value(&plan).unwrap();
    assert_eq!(wire["token_source"], "server_reported");
    assert_eq!(wire["timing_comparability_key"], server);
    let back: EvalRunPlanDocument = serde_json::from_value(wire).unwrap();
    assert_eq!(back.validated_timing_key(), Some(server.as_str()));
    let client = super::plan::timing_comparability_key(&score, Some("client_counted")).unwrap();
    assert_ne!(
        server, client,
        "different token-count provenance is not comparable timing"
    );
    plan.token_source = Some("client_counted".into());
    assert!(
        plan.validated_timing_key().is_none(),
        "a crossed label/key is not a valid timing facet"
    );
    for absent_or_unknown in [None, Some("unrecorded"), Some("other")] {
        assert!(super::plan::timing_comparability_key(&score, absent_or_unknown).is_none());
    }
    assert!(
        super::plan::timing_comparability_key("not-a-recorded-score-key", Some("server_reported"))
            .is_none()
    );
    // The stored score key never carries provenance (computed before the
    // producer derives the facet), so setting or changing provenance leaves
    // reward comparability untouched.
    plan.token_source = Some("server_reported".into());
    plan.timing_comparability_key = Some(server.clone());
    assert_eq!(
        plan.comparability_key, score,
        "provenance must not alter reward comparability"
    );
}

/// Which pass a post-crash continuation runs.
#[derive(Clone, Copy)]
enum CrashPass {
    Resume,
    Regrade,
}

/// Run exactly one pass: a released owner must never leave a Busy window.
async fn crash_pass_once(
    pass: CrashPass,
    run_dir: &Path,
    tasks: impl FnOnce() -> BTreeMap<String, BoundHarborTask>,
    services: impl FnOnce() -> EvalRunServices,
) -> Result<EvalRunOutcome, EvalRunError> {
    // The pass takes the run-directory owner from its caller, so a run
    // directory another process holds is refused here, where the caller takes
    // it, rather than inside the pass.
    let owner = RunDirLock::acquire(run_dir)?;
    match pass {
        CrashPass::Resume => local(resume_eval_run(&owner, tasks(), services())).await,
        CrashPass::Regrade => local(regrade_eval_run(&owner, tasks(), services())).await,
    }
}

/// The post-crash pass must succeed immediately; Busy names the lock holder.
async fn pass_after_crash(
    pass: CrashPass,
    run_dir: &Path,
    fixture: &Fixture,
    context: &str,
    services: impl FnOnce() -> EvalRunServices,
) -> EvalRunOutcome {
    let tasks: Box<dyn Fn() -> BTreeMap<String, BoundHarborTask> + '_> = match pass {
        CrashPass::Resume => Box::new(move || fixture.tasks_for_resume()),
        CrashPass::Regrade => Box::new(move || fixture.tasks()),
    };
    match crash_pass_once(pass, run_dir, tasks, services).await {
        Ok(outcome) => outcome,
        Err(EvalRunError::Busy(path)) => panic!(
            "{context}: run directory {} remained busy after its owner dropped; {}",
            path.display(),
            plan_lock_holders(run_dir)
        ),
        Err(error) => panic!("{context}: {error}"),
    }
}

/// A post-crash pass must return the expected refusal immediately; Busy
/// indicates an ownership regression and names the lock holder.
async fn expect_refusal_after_crash(
    pass: CrashPass,
    run_dir: &Path,
    tasks: impl FnOnce() -> BTreeMap<String, BoundHarborTask>,
    context: &str,
    services: impl FnOnce() -> EvalRunServices,
) -> EvalRunError {
    match crash_pass_once(pass, run_dir, tasks, services).await {
        Ok(outcome) => panic!("{context}: the pass unexpectedly completed: {outcome:?}"),
        Err(EvalRunError::Busy(path)) => panic!(
            "{context}: run directory {} remained busy after its owner dropped; {}",
            path.display(),
            plan_lock_holders(run_dir)
        ),
        Err(error) => error,
    }
}

/// Names the pid that acquired the `plan.json` flock. /proc/locks does not
/// identify every holder of the open file description: a forked inheritor
/// still appears under the acquiring pid. An empty answer means only that
/// no matching entry was observed at diagnosis time.
#[cfg(target_os = "linux")]
fn plan_lock_holders(run_dir: &Path) -> String {
    use std::os::unix::fs::MetadataExt;
    let plan = run_dir.join("plan.json");
    let Ok(metadata) = std::fs::metadata(&plan) else {
        return format!("{} does not exist", plan.display());
    };
    // /proc/locks prints the device triplet zero-padded hex (fs/locks.c:
    // "%02x:%02x:%llu"); match that spelling exactly.
    let key = format!(
        "{:02x}:{:02x}:{}",
        libc::major(metadata.dev()),
        libc::minor(metadata.dev()),
        metadata.ino()
    );
    let Ok(locks) = std::fs::read_to_string("/proc/locks") else {
        return "/proc/locks is unreadable".to_owned();
    };
    let holders: Vec<&str> = locks
        .lines()
        .filter(|line| {
            let fields: Vec<_> = line
                .split_whitespace()
                .filter(|field| *field != "->")
                .collect();
            fields.get(1) == Some(&"FLOCK") && fields.get(5) == Some(&key.as_str())
        })
        .collect();
    if holders.is_empty() {
        format!("no /proc/locks entry for {key}: the lock was released before diagnosis")
    } else {
        format!("/proc/locks entries for {key}: {}", holders.join(" ; "))
    }
}

#[cfg(not(target_os = "linux"))]
fn plan_lock_holders(run_dir: &Path) -> String {
    let _ = run_dir;
    "lock-holder diagnosis requires Linux /proc/locks".to_owned()
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_names_execute_and_resume_as_distinct_journaled_trials() {
    let fixture = Fixture::new(config(&["shared", "shared"], &["p"], serde_json::json!({})));
    let state = FakeContainerState::new(FakeScript::default());
    let sessions = sessions(&[("shared", GOLD)]);
    let tasks = fixture.tasks();
    assert_eq!(tasks.len(), 2);
    let plan = fixture.plan(&tasks);
    assert_eq!(plan.environment.as_ref().unwrap().len(), 2);
    let run_dir = fixture.run_dir("duplicates");
    let outcome = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert_eq!(outcome.counts.scored, 2);
    let rows = results(&run_dir);
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows.iter()
            .map(|row| row["task_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["shared.00000000", "shared.00000001"])
    );
    assert_eq!(
        read_plan(&run_dir)
            .unwrap()
            .tasks
            .iter()
            .map(|task| task.ordinal)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );
    let records = read_journal(&run_dir.join("journal.jsonl")).unwrap();
    let finals = super::assembly::final_outcomes(&[records]);
    assert_eq!(finals.len(), 2);
    for outcome in finals.values() {
        assert!(
            run_dir
                .join(outcome.key.directory().as_str())
                .join("trial.json")
                .is_file()
        );
    }
    let before = std::fs::read(run_dir.join("results.jsonl")).unwrap();
    local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert_eq!(
        before,
        std::fs::read(run_dir.join("results.jsonl")).unwrap()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_suite_scores_every_trial_and_journals_in_order() {
    let fixture = Fixture::new(config(
        &["alpha", "beta"],
        &["a", "b"],
        serde_json::json!({ "repetitions": 2, "seed": 3, "concurrency": { "trials": 3 } }),
    ));
    let state = FakeContainerState::new(FakeScript::default());
    let sessions = sessions(&[("alpha", GOLD), ("beta", WRONG)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("suite runs");
    assert!(outcome.complete);
    assert_eq!(outcome.counts.repetitions, 8);
    assert_eq!(outcome.counts.scored, 8);
    assert_eq!(outcome.counts.passed, 4);
    let rows = results(&run_dir);
    assert_eq!(rows.len(), 8);
    for row in &rows {
        let expected = if row["task_id"] == "alpha" { 1.0 } else { 0.0 };
        assert_eq!(row["reward"], serde_json::json!(expected), "{row}");
        assert_eq!(row["status"], "finished");
        assert!(
            row.get("trial_index").is_none(),
            "results carry outcomes only"
        );
    }
    // The results follow the planned interleaved order.
    let order = repetition_order(
        &[(0, "alpha".to_owned()), (1, "beta".to_owned())],
        &["a".to_owned(), "b".to_owned()],
        2,
        3,
    )
    .unwrap();
    for (row, trial) in rows.iter().zip(&order) {
        assert_eq!(row["task_id"], trial.task_id.as_str());
        assert_eq!(
            row["endpoint_profile_id"],
            trial.endpoint_profile_id.as_str()
        );
        assert_eq!(row["repetition_index"], trial.repetition_index);
    }
    let events = journal_events(&run_dir);
    assert!(matches!(
        events.first(),
        Some(EvalJournalEvent::Opened { generation: 0, .. })
    ));
    assert!(matches!(
        events.last(),
        Some(EvalJournalEvent::Closed { complete: true })
    ));
    let started = events
        .iter()
        .filter(|event| matches!(event, EvalJournalEvent::TrialStarted { .. }))
        .count();
    assert_eq!(started, 8);
    // Every trial directory holds the durable agent and verify records.
    for profile in ["a", "b"] {
        let records = std::fs::read_to_string(run_dir.join(format!("records/{profile}.jsonl")))
            .expect("profile records");
        assert_eq!(records.lines().count(), 4, "one scripted call per trial");
        for line in records.lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            assert!(row["task_id"].is_string() && row["agent_path"].is_string());
        }
    }
    assert_eq!(state.live_containers(), 0, "every environment closed");
}

/// Claim 1: resume from a journal truncated at any record gives the
/// identical results digest.
#[tokio::test(flavor = "current_thread")]
async fn resume_from_any_journal_truncation_reproduces_the_results_digest() {
    let fixture = Fixture::new_scratch(config(
        &["alpha", "beta"],
        &["a", "b"],
        serde_json::json!({ "seed": 11, "concurrency": { "trials": 2 } }),
    ));
    let sessions = sessions(&[("alpha", GOLD), ("beta", WRONG)]);
    let reference_dir = fixture.run_dir("reference");
    let tasks = fixture.tasks();
    let reference = local(run_eval_run(
        &reference_dir,
        fixture.plan(&tasks),
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .expect("reference run");
    let records = read_journal(&reference_dir.join("journal.jsonl"))
        .unwrap()
        .len() as u64;
    assert!(records > 8);
    for crash_at in 0..records {
        let run_dir = fixture.run_dir(&format!("crash-{crash_at}"));
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let crashed = local(run_eval_run(
            &run_dir,
            plan,
            tasks,
            services(
                &FakeContainerState::new(FakeScript::default()),
                &sessions,
                EvalRunHooks {
                    crash_after_record: Some(crash_at),
                    crash_before_finished: None,
                    fail_records_write: None,
                    fail_raw_write: None,
                    fail_raw_directory_sync: None,
                    ..Default::default()
                },
                policy(),
            ),
        ))
        .await;
        match &crashed {
            // The crash point is past the last record (Closed): the run is
            // complete; resuming a closed run changes nothing.
            Ok(_) => {}
            Err(error) => assert!(matches!(error, EvalRunError::InjectedCrash), "{crashed:?}"),
        }
        let resumed = pass_after_crash(
            CrashPass::Resume,
            &run_dir,
            &fixture,
            &format!("resume after record {crash_at}"),
            || {
                services(
                    &FakeContainerState::new(FakeScript::default()),
                    &sessions,
                    EvalRunHooks::default(),
                    policy(),
                )
            },
        )
        .await;
        assert_eq!(
            resumed.results_sha256, reference.results_sha256,
            "crash after record {crash_at}"
        );
        assert_eq!(
            std::fs::read(run_dir.join("results.jsonl")).unwrap(),
            std::fs::read(reference_dir.join("results.jsonl")).unwrap()
        );
        assert!(resumed.complete);
    }
}

impl Fixture {
    /// Resume re-binds the same members (the synthetic plan's digests are
    /// name-derived, so a fresh bind matches).
    fn tasks_for_resume(&self) -> BTreeMap<String, BoundHarborTask> {
        self.tasks()
    }
}

/// Claim 2: a verify-only retry never reruns the agent.
#[tokio::test(flavor = "current_thread")]
async fn a_verifier_fault_reruns_verify_only_and_never_the_agent() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "alpha".to_owned(),
            op: FakeOperation::Verifier,
            times: 1,
        }],
        ..FakeScript::default()
    });
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("suite runs");
    assert!(outcome.complete);
    assert_eq!(outcome.counts.passed, 1);
    let log = state.log();
    assert_eq!(
        log.iter()
            .filter(|entry| entry.as_str() == "agent:alpha")
            .count(),
        1,
        "the agent ran once: {log:?}"
    );
    assert_eq!(
        log.iter()
            .filter(|entry| entry.as_str() == "verify:alpha")
            .count(),
        2,
        "{log:?}"
    );
    let events = journal_events(&run_dir);
    let retry = events
        .iter()
        .find_map(|event| match event {
            EvalJournalEvent::TrialRetry {
                key, verify_only, ..
            } => Some((key.clone(), *verify_only)),
            _ => None,
        })
        .expect("a retry was journaled");
    assert!(retry.1, "verify only");
    let starts: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            EvalJournalEvent::TrialStarted { key, verify_only } => {
                Some((key.trial_index, *verify_only))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        starts,
        [(0, false), (0, true)],
        "the same trial key, verify only"
    );
    let trial = run_dir.join(retry.0.directory().as_str());
    for path in [
        "verify-0/verification.json",
        "verify-1/verification.json",
        "patch.diff",
        "trial.json",
    ] {
        assert!(trial.join(path).is_file(), "{path}");
    }
    let rerun: Value =
        serde_json::from_slice(&std::fs::read(trial.join("verify-1/verification.json")).unwrap())
            .unwrap();
    assert_eq!(rerun["classification"]["kind"], "scored");
    assert_eq!(rerun["reward"], 1.0);
    // The sealed report resolves through the blob resolver.
    use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
    let report: aiperf_core::model::agent::trajectory::BlobRef =
        serde_json::from_value(rerun["report"].clone()).expect("a sealed report");
    let bytes = FileBlobResolver::open(&trial.join("verify-1").canonicalize().unwrap())
        .expect("store")
        .resolve(&report)
        .expect("resolves");
    let sealed: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(sealed["kind"], "verified");
}

#[tokio::test(flavor = "current_thread")]
async fn authored_verifier_no_reward_settles_once_without_infrastructure_retry() {
    for (fault, expected) in [
        (Some(FakeOperation::VerifierNoReward), "reward_absent"),
        (Some(FakeOperation::VerifierInvalidReward), "reward_invalid"),
        (None, "verifier_timeout"),
    ] {
        let mut configured = config(&["alpha"], &["a"], serde_json::json!({}));
        configured.sandbox.as_mut().unwrap().verify = VerifyMode::Authored;
        let fixture = Fixture::new(configured);
        let mut tasks = fixture.tasks();
        let state = FakeContainerState::new(FakeScript {
            faults: fault
                .map(|op| {
                    vec![FakeFault {
                        task: "alpha".into(),
                        op,
                        times: 1,
                    }]
                })
                .unwrap_or_default(),
            ..FakeScript::default()
        });
        let mut blocked = if fault.is_none() {
            tasks.get_mut("alpha").unwrap().manifest.verifier_timeout =
                Some(std::time::Duration::from_secs(1));
            Some(state.block_next_verifier())
        } else {
            None
        };
        let sessions = sessions(&[("alpha", GOLD)]);
        let run_dir = fixture.run_dir("run");
        let outcome = local(run_eval_run(
            &run_dir,
            fixture.plan(&tasks),
            tasks,
            services(&state, &sessions, EvalRunHooks::default(), policy()),
        ))
        .await
        .unwrap();
        assert!(outcome.complete, "{expected}");
        if let Some(blocked) = &mut blocked {
            assert!(blocked.try_recv().is_ok());
        }
        let events = journal_events(&run_dir);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, EvalJournalEvent::TrialRetry { .. }))
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, EvalJournalEvent::TrialStarted { .. }))
                .count(),
            1
        );
        let record = events.iter().find_map(|event| match event {
            EvalJournalEvent::TrialFinished { classification: TrialClassification::Excluded { reason: crate::model::report::classification::ExclusionReason::InvalidVerifier }, reward: None, record, .. } => Some(record),
            _ => None,
        }).expect("one terminal null-reward trial");
        let document: Value =
            serde_json::from_slice(&std::fs::read(run_dir.join(record.as_str())).unwrap()).unwrap();
        assert_eq!(document["verification"]["kind"], "no_reward");
        assert_eq!(document["verification"]["cause"], expected);
        assert!(document["reward"].is_null());
        let verify_dir = run_dir.join(record.as_str()).parent().unwrap().to_owned();
        let diagnostics: Value =
            serde_json::from_slice(&std::fs::read(verify_dir.join("verifier-files.json")).unwrap())
                .unwrap();
        // Preparation creates /logs/verifier even when the verifier times out
        // before writing anything. Collecting that empty directory succeeds;
        // the no-reward cause above records the verification failure separately.
        assert_eq!(diagnostics["status"], "ok");
        if fault.is_some() {
            assert_eq!(
                std::fs::read(verify_dir.join("verifier-files/output.json")).unwrap(),
                b"{\"fixture\":true}"
            );
            assert_eq!(
                std::fs::read(verify_dir.join("verifier-files/nested/runner.log")).unwrap(),
                b"fixture runner"
            );
        } else {
            assert_eq!(
                std::fs::read_dir(verify_dir.join("verifier-files"))
                    .unwrap()
                    .count(),
                0,
                "timed-out verifier leaves a successfully collected empty directory"
            );
        }
        assert_eq!(
            state
                .log()
                .iter()
                .filter(|entry| entry.as_str() == "agent:alpha")
                .count(),
            1
        );
        assert_eq!(state.live_containers(), 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn settled_artifact_collection_failure_grades_but_ambiguous_exports_stay_fenced() {
    for (verify, operation, is_gradeable) in [
        (
            VerifyMode::Authored,
            FakeOperation::ArtifactExportRefused,
            true,
        ),
        (VerifyMode::Authored, FakeOperation::ArtifactExport, false),
        (VerifyMode::Fresh, FakeOperation::ArtifactExport, false),
    ] {
        let mut configured = config(
            &["alpha"],
            &["a"],
            serde_json::json!({"retry": {"max_trials": 1}}),
        );
        configured.sandbox.as_mut().unwrap().verify = verify;
        let fixture = Fixture::new(configured);
        let mut tasks = fixture.tasks();
        tasks
            .get_mut("alpha")
            .unwrap()
            .set_test_declared_artifacts(vec![
                crate::model::wire::plan::ArtifactSpec::collected_for_service(
                    "/logs/artifacts".into(),
                    None,
                    Vec::new(),
                    crate::model::wire::plan::ComposeServiceName::main(),
                ),
            ]);
        let state = FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "alpha".into(),
                op: operation,
                times: 1,
            }],
            ..FakeScript::default()
        });
        let sessions = sessions(&[("alpha", GOLD)]);
        let run_dir = fixture.run_dir("run");
        let outcome = local(run_eval_run(
            &run_dir,
            fixture.plan(&tasks),
            tasks,
            services(&state, &sessions, EvalRunHooks::default(), policy()),
        ))
        .await
        .unwrap();
        let log = state.log();
        let expected_fault = if is_gradeable {
            "artifact-export-refused:alpha"
        } else {
            "artifact-export-fault:alpha"
        };
        assert_eq!(
            log.iter()
                .filter(|entry| entry.as_str() == expected_fault)
                .count(),
            1
        );
        assert_eq!(
            log.iter()
                .filter(|entry| entry.as_str() == "agent:alpha")
                .count(),
            1
        );
        let events = journal_events(&run_dir);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, EvalJournalEvent::TrialRetry { .. }))
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, EvalJournalEvent::TrialStarted { .. }))
                .count(),
            1
        );
        if is_gradeable {
            assert!(outcome.complete, "{log:?}");
            assert_eq!(outcome.counts.passed, 1);
            assert_eq!(
                log.iter()
                    .filter(|entry| entry.as_str() == "verify:alpha")
                    .count(),
                1
            );
            let trial_dir = run_dir.join("trials/a/alpha/rep-0/trial-0");
            let document =
                super::trial_worker::read_trial_document(&trial_dir).expect("trial.json parses");
            let seal = document
                .artifacts
                .as_ref()
                .expect("a completed failed collection still records the original capture seal");
            let restored = crate::runs::trial::reload_raw_artifacts(&trial_dir, seal)
                .expect("the sealed capture reloads against the original document");
            assert!(
                restored.iter().any(|artifact| matches!(
                    artifact.outcome,
                    crate::runs::trial::ArtifactOutcome::Unavailable
                )),
                "the completed utility failure reloads as unavailable, never a dropped artifact"
            );
            assert_eq!(results(&run_dir)[0]["reward"], 1.0);
        } else {
            assert!(!outcome.complete);
            assert_eq!(outcome.counts.infrastructure_failed, 1);
            assert!(!log.iter().any(|entry| entry.as_str() == "verify:alpha"));
        }
        assert_eq!(state.live_containers(), 0);
    }
}

/// Claim 3: one failure never aborts the others.
#[tokio::test(flavor = "current_thread")]
async fn one_failing_trial_never_aborts_the_others() {
    let fixture = Fixture::new(config(
        &["alpha", "bad", "gamma"],
        &["a"],
        serde_json::json!({ "retry": { "max_trials": 2 }, "concurrency": { "trials": 1 } }),
    ));
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "bad".to_owned(),
            op: FakeOperation::Create,
            times: 100,
        }],
        ..FakeScript::default()
    });
    let sessions = sessions(&[("alpha", GOLD), ("bad", GOLD), ("gamma", GOLD)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("one failure is not a suite failure");
    assert!(
        !outcome.complete,
        "an infrastructure-failed trial marks the run incomplete"
    );
    assert_eq!(outcome.counts.passed, 2);
    assert_eq!(outcome.counts.infrastructure_failed, 1);
    let rows = results(&run_dir);
    let bad = rows.iter().find(|row| row["task_id"] == "bad").unwrap();
    assert_eq!(
        bad["classification"],
        serde_json::json!({ "kind": "infrastructure_failed", "cause": "environment_open", "trials": 2 })
    );
    assert_eq!(reward_of(&rows, "alpha", "a"), 1.0);
    assert_eq!(reward_of(&rows, "gamma", "a"), 1.0);
    assert!(matches!(
        journal_events(&run_dir).last(),
        Some(EvalJournalEvent::Closed { complete: false })
    ));
}

/// Re-binding recomputes the comparability key under the current domain, so
/// a plan keyed under any other domain does not re-bind to the digest its
/// journal opened with: `eval resume` and `eval regrade` refuse it.
#[test]
fn a_plan_keyed_under_another_domain_does_not_rebind() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    // Positive control: this build's own plan re-binds to its digest.
    assert_eq!(bound_digest(&plan, &tasks).unwrap(), plan.digest().unwrap());
    for domain in [
        &b"aiperf:eval-comparability-key-foreign-a\0"[..],
        &b"aiperf:eval-comparability-key-foreign-b\0"[..],
    ] {
        let mut keyed_other = plan.clone();
        keyed_other.comparability_key = super::plan::comparability_key_under(
            domain,
            &plan.config,
            &plan.lock_sha256,
            &plan.selection_sha256,
            &plan.agent_definition_digest,
            plan.image_ledger_sha256.as_deref(),
            &plan.aiperf,
        )
        .unwrap();
        assert_ne!(keyed_other.comparability_key, plan.comparability_key);
        assert_ne!(
            bound_digest(&keyed_other, &tasks).unwrap(),
            keyed_other.digest().unwrap(),
            "a plan keyed under {} must not re-bind to its own digest",
            String::from_utf8_lossy(domain)
        );
        assert_eq!(
            bound_digest(&keyed_other, &tasks).unwrap(),
            plan.digest().unwrap(),
            "re-binding mints this build's key"
        );
    }
}

/// Claim 5: a plan-key mismatch is refused.
#[tokio::test(flavor = "current_thread")]
async fn resume_refuses_a_plan_key_mismatch() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let crashed = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks {
                crash_after_record: Some(1),
                crash_before_finished: None,
                fail_records_write: None,
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            },
            policy(),
        ),
    ))
    .await;
    assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
    // An edited plan (another seed) no longer matches the journal.
    let plan_path = run_dir.join("plan.json");
    let original = std::fs::read(&plan_path).unwrap();
    let mut edited: Value = serde_json::from_slice(&original).unwrap();
    edited["config"]["run"]["seed"] = serde_json::json!(99);
    std::fs::write(&plan_path, serde_json::to_vec(&edited).unwrap()).unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    let error = expect_refusal_after_crash(
        CrashPass::Resume,
        &run_dir,
        || fixture.tasks(),
        "plan-mismatch resume",
        || services(&state, &sessions, EvalRunHooks::default(), policy()),
    )
    .await;
    assert!(
        matches!(error, EvalRunError::PlanMismatch { .. }),
        "{error}"
    );
    assert!(state.log().is_empty(), "nothing was provisioned");
    // A re-bound member whose package changed is refused too.
    std::fs::write(&plan_path, &original).unwrap();
    let error = expect_refusal_after_crash(
        CrashPass::Resume,
        &run_dir,
        || {
            let mut changed = fixture.tasks();
            changed
                .get_mut("alpha")
                .unwrap()
                .manifest
                .normalized_package_digest = ArtifactDigest::from_bytes(b"other package");
            changed
        },
        "package-mismatch resume",
        || services(&state, &sessions, EvalRunHooks::default(), policy()),
    )
    .await;
    assert!(error.to_string().contains("no longer matches"), "{error}");
    assert!(state.log().is_empty());
}

/// Claim 8: records survive resume — a crash after a trial's records
/// are written but before `TrialFinished`, and one right after it, both
/// resume to `records/<profile>.jsonl` holding exactly the journaled
/// trials' records, none duplicated or lost.
#[tokio::test(flavor = "current_thread")]
async fn records_survive_resume_exactly_once() {
    let fixture = Fixture::new(config(
        &["alpha", "beta", "gamma"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    ));
    let sessions = sessions(&[("alpha", GOLD), ("beta", GOLD), ("gamma", WRONG)]);
    let first_key = |plan: &EvalRunPlanDocument| {
        let (order, _) = trial_keys(plan).unwrap();
        TrialKey {
            repetition: order[1].clone(),
            trial_index: 0,
        }
    };
    for before_journal in [true, false] {
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let key = first_key(&plan);
        let run_dir = fixture.run_dir(&format!("run-{before_journal}"));
        let hooks = if before_journal {
            EvalRunHooks {
                crash_after_record: None,
                crash_before_finished: Some(key.clone()),
                fail_records_write: None,
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            }
        } else {
            // Opened, then per trial Started + Finished: the second
            // trial's Finished is record 4.
            EvalRunHooks {
                crash_after_record: Some(4),
                crash_before_finished: None,
                fail_records_write: None,
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            }
        };
        let state = FakeContainerState::new(FakeScript::default());
        let crashed = local(run_eval_run(
            &run_dir,
            plan,
            tasks,
            services(&state, &sessions, hooks, policy()),
        ))
        .await;
        assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
        let trial_dir = run_dir.join(key.directory().as_str());
        assert!(
            trial_dir.join("records.jsonl").is_file(),
            "records precede the journal record"
        );
        let resumed_state = FakeContainerState::new(FakeScript::default());
        let outcome = pass_after_crash(CrashPass::Resume, &run_dir, &fixture, "resumes", || {
            services(&resumed_state, &sessions, EvalRunHooks::default(), policy())
        })
        .await;
        assert!(outcome.complete);
        assert_eq!(outcome.counts.passed, 2);
        if before_journal {
            // The unjournaled trial had its patch: only Verify reran.
            assert!(trial_dir.join("verify-1/verification.json").is_file());
            assert!(
                !resumed_state
                    .log()
                    .iter()
                    .any(|entry| entry == &format!("agent:{}", key.repetition.task_id)),
                "resume reran Verify only for the frozen trial"
            );
        }
        // Expected: every journaled trial's raw rows, augmented, once, in
        // journal order.
        let mut expected = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for event in journal_events(&run_dir) {
            if let EvalJournalEvent::TrialFinished { key, .. } = event
                && seen.insert(key.clone())
            {
                let rows = std::fs::read_to_string(
                    run_dir.join(key.directory().as_str()).join("records.jsonl"),
                )
                .unwrap();
                for row in rows.lines() {
                    let mut value: Value = serde_json::from_str(row).unwrap();
                    let object = value.as_object_mut().unwrap();
                    let agent_path = object
                        .get("x_correlation_id")
                        .cloned()
                        .unwrap_or(Value::Null);
                    object.insert(
                        "task_id".to_owned(),
                        Value::from(key.repetition.task_id.clone()),
                    );
                    object.insert(
                        "repetition_index".to_owned(),
                        Value::from(key.repetition.repetition_index),
                    );
                    object.insert("trial_index".to_owned(), Value::from(key.trial_index));
                    object.insert("agent_path".to_owned(), agent_path);
                    expected.push(serde_json::to_string(&value).unwrap());
                }
            }
        }
        let actual: Vec<String> = std::fs::read_to_string(run_dir.join("records/a.jsonl"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            actual, expected,
            "raw line comparison (before_journal={before_journal})"
        );
        assert_eq!(
            actual.len(),
            3,
            "three trials, one call each, none duplicated"
        );
        let unique: std::collections::BTreeSet<_> = actual.iter().collect();
        assert_eq!(unique.len(), actual.len());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn transient_provider_failures_retry_and_auth_aborts_the_profile() {
    let fixture = Fixture::new(config(
        &["alpha", "beta"],
        &["a"],
        serde_json::json!({ "retry": { "max_trials": 2 }, "concurrency": { "trials": 1 } }),
    ));
    let state = FakeContainerState::new(FakeScript::default());
    let mut scripted = ScriptedSessions::default();
    scripted
        .commands
        .insert("alpha".to_owned(), vec![GOLD.to_owned()]);
    scripted
        .commands
        .insert("beta".to_owned(), vec![GOLD.to_owned()]);
    scripted.stops.insert(
        "alpha".to_owned(),
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Auth,
        },
    );
    let scripted = Arc::new(scripted);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &scripted, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("suite runs");
    let events = journal_events(&run_dir);
    let aborted = events.iter().any(|event| {
        matches!(event, EvalJournalEvent::ProfileAborted { endpoint_profile_id, class: ProviderFailureClass::Auth } if endpoint_profile_id == "a")
    });
    // Whether beta ran depends on the shuffled order; when alpha ran first,
    // the profile is aborted and beta is not run.
    let rows = results(&run_dir);
    let alpha = rows.iter().find(|row| row["task_id"] == "alpha").unwrap();
    assert_eq!(alpha["classification"]["kind"], "excluded");
    let beta = rows.iter().find(|row| row["task_id"] == "beta").unwrap();
    if aborted {
        assert_eq!(beta["status"], "not_run");
        assert!(!outcome.complete);
    }
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, EvalJournalEvent::TrialRetry { .. })),
        "auth is never retried"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_stale_environment_disclosure_is_refused_before_anything_runs() {
    for (case, expected) in [
        (
            "altered",
            "environment disclosure no longer matches the bound tasks",
        ),
        (
            "missing",
            "environment disclosure does not cover the planned tasks",
        ),
        (
            "extra",
            "environment disclosure does not cover the planned tasks",
        ),
    ] {
        let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
        let tasks = fixture.tasks();
        let mut plan = fixture.plan(&tasks);
        let environment = plan.environment.as_mut().unwrap();
        match case {
            "altered" => {
                environment
                    .get_mut("alpha")
                    .unwrap()
                    .unenforced_requests
                    .storage_mb = Some(1)
            }
            "missing" => {
                environment.remove("alpha");
            }
            "extra" => {
                environment.insert("ghost".to_owned(), environment["alpha"].clone());
            }
            _ => panic!("unexpected test case"),
        }
        let run_dir = fixture.run_dir("run");
        let state = FakeContainerState::new(FakeScript::default());
        let error = local(run_eval_run(
            &run_dir,
            plan,
            tasks,
            services(
                &state,
                &sessions(&[("alpha", GOLD)]),
                EvalRunHooks::default(),
                policy(),
            ),
        ))
        .await
        .expect_err("refused");
        assert!(
            matches!(&error, EvalRunError::Plan(reason) if reason == expected),
            "{case}: {error}"
        );
        assert!(!run_dir.exists(), "{case}: nothing was created");
        assert!(state.log().is_empty(), "{case}: nothing was provisioned");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn regrade_reverifies_frozen_patches_into_a_new_generation() {
    let fixture = Fixture::new(config(&["alpha", "beta"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD), ("beta", WRONG)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    let first = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("run");
    let journal_before = std::fs::read(run_dir.join("journal.jsonl")).unwrap();
    let records_before = std::fs::read(run_dir.join("records/a.jsonl")).unwrap();
    let regrade_state = FakeContainerState::new(FakeScript::default());
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&regrade_state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("regrade");
    assert_eq!(regraded.generation, 1);
    assert_eq!(
        regraded.results_sha256, first.results_sha256,
        "same patches, same rewards"
    );
    assert_eq!(
        std::fs::read(run_dir.join("journal.jsonl")).unwrap(),
        journal_before,
        "generation 0 untouched"
    );
    assert_eq!(
        std::fs::read(run_dir.join("records/a.jsonl")).unwrap(),
        records_before
    );
    let regrade_log = regrade_state.log();
    assert!(
        !regrade_log.iter().any(|entry| entry.starts_with("agent:")),
        "{regrade_log:?}"
    );
    assert_eq!(
        regrade_log
            .iter()
            .filter(|entry| entry.starts_with("verify:"))
            .count(),
        2
    );
    let generation: Vec<_> = read_journal(&run_dir.join("journal.1.jsonl"))
        .unwrap()
        .into_iter()
        .map(|record| record.event)
        .collect();
    assert!(matches!(
        generation.first(),
        Some(EvalJournalEvent::Opened { generation: 1, .. })
    ));
    assert!(matches!(
        generation.last(),
        Some(EvalJournalEvent::Closed { complete: true })
    ));
    let next = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&regrade_state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert_eq!(next.generation, 2);
    for generation in 0..=2 {
        let verify_dir = run_dir.join(format!("trials/a/alpha/rep-0/trial-0/verify-{generation}"));
        assert_eq!(
            std::fs::read(verify_dir.join("verifier-files/output.json")).unwrap(),
            b"{\"fixture\":true}"
        );
        assert_eq!(
            std::fs::read(verify_dir.join("verifier-files/nested/runner.log")).unwrap(),
            b"fixture runner"
        );
        assert_eq!(
            std::fs::read(verify_dir.join("verifier-files/reward.json")).unwrap(),
            b"{\"reward\":1}"
        );
    }
    let retained = ["journal.jsonl", "journal.2.jsonl", "results.jsonl"]
        .map(|name| (name, std::fs::read(run_dir.join(name)).unwrap()));
    std::fs::remove_file(run_dir.join("journal.1.jsonl")).unwrap();
    let rejected = FakeContainerState::new(FakeScript::default());
    assert!(
        local(resume_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            fixture.tasks(),
            services(&rejected, &sessions, EvalRunHooks::default(), policy()),
        ))
        .await
        .is_err()
    );
    assert!(
        local(regrade_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            fixture.tasks(),
            services(&rejected, &sessions, EvalRunHooks::default(), policy()),
        ))
        .await
        .is_err()
    );
    assert!(super::progress::read_status(&run_dir).is_err());
    assert!(rejected.log().is_empty());
    assert!(!run_dir.join("journal.1.jsonl").exists());
    for (name, bytes) in retained {
        assert_eq!(std::fs::read(run_dir.join(name)).unwrap(), bytes, "{name}");
    }
}

/// L2 (resume): a crashed trial holding a frozen patch resumes Verify only —
/// the scheduler never reruns its agent phase.
#[tokio::test(flavor = "current_thread")]
async fn resume_reverifies_a_crashed_attempts_frozen_patch() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key = TrialKey {
        repetition: order[0].clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    let crashed = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &state,
            &sessions,
            EvalRunHooks {
                crash_after_record: None,
                crash_before_finished: Some(key.clone()),
                fail_records_write: None,
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            },
            policy(),
        ),
    ))
    .await;
    assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
    let trial_dir = run_dir.join(key.directory().as_str());
    assert!(
        trial_dir.join("verify-0/verification.json").is_file(),
        "the crashed trial verified once"
    );
    let resumed_state = FakeContainerState::new(FakeScript::default());
    let outcome = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&resumed_state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("resume");
    assert!(outcome.complete);
    let log = resumed_state.log();
    assert_eq!(
        log.iter()
            .filter(|entry| entry.as_str() == "agent:alpha")
            .count(),
        0,
        "a frozen patch resumes verify-only: {log:?}"
    );
    assert!(
        trial_dir.join("verify-1/verification.json").is_file(),
        "the resume re-verifies the frozen patch"
    );
    assert_eq!(reward_of(&results(&run_dir), "alpha", "a"), 1.0);
}

/// Every `trial.json` under `dir`.
fn trial_documents(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(trial_documents(&path));
        } else if path.file_name().is_some_and(|name| name == "trial.json") {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// Every frozen trial records the provision-time baseline tree
/// its patch is relative to, and a verify-only rerun of a trial without
/// one (a patch frozen against `HEAD` before the baseline) is refused: no
/// verifier runs on it under the baseline apply semantics.
#[tokio::test(flavor = "current_thread")]
async fn regrade_refuses_a_patch_frozen_without_a_provision_baseline() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("run");
    let documents = trial_documents(&run_dir);
    assert!(!documents.is_empty());
    for path in &documents {
        let mut document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(
            document["base_tree"], "7ee07ee07ee07ee07ee07ee07ee07ee07ee07ee0",
            "{document}"
        );
        // Rewrite it as a pre-baseline document.
        document.as_object_mut().unwrap().remove("base_tree");
        std::fs::write(path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    }
    let regrade_state = FakeContainerState::new(FakeScript::default());
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&regrade_state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await;
    let regrade_log = regrade_state.log();
    assert!(
        !regrade_log.iter().any(|entry| entry.starts_with("verify:")),
        "a pre-baseline patch must never reach a verifier: {regrade_log:?}"
    );
    // The regrade itself completes: every re-verification is refused by the
    // worker's base_tree guard and recorded as the existing refusal class for
    // run-directory evidence a verify-only rerun cannot use (the same terminal
    // as a patch whose digest no longer matches).
    let regraded = regraded.expect("the regrade completes with the refusals recorded");
    assert_eq!(regraded.generation, 1);
    let finished: Vec<_> = read_journal(&run_dir.join("journal.1.jsonl"))
        .unwrap()
        .into_iter()
        .filter_map(|record| match record.event {
            EvalJournalEvent::TrialFinished { classification, .. } => Some(classification),
            _ => None,
        })
        .collect();
    assert!(!finished.is_empty());
    assert!(
        finished.iter().all(|classification| matches!(
            classification,
            TrialClassification::InfrastructureFailed {
                cause: aiperf_core::model::agent::stop::InfrastructureCause::TrajectoryStorage,
                ..
            }
        )),
        "{finished:?}"
    );
}

/// A regrade continued
/// from its journal truncated at any record — including between a
/// verify-only infrastructure failure's `TrialFinished` and its retry
/// decision, and right after the journaled retry — reaches the identical
/// results as the uninterrupted regrade.
#[tokio::test(flavor = "current_thread")]
async fn a_regrade_continued_from_any_truncation_keeps_its_retries() {
    let fixture = Fixture::new_scratch(config(&["alpha", "beta"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD), ("beta", WRONG)]);
    let faulting = || {
        FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "alpha".to_owned(),
                op: FakeOperation::Verifier,
                times: 1,
            }],
            ..FakeScript::default()
        })
    };
    let closed_run = |name: &str| {
        let run_dir = fixture.run_dir(name);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let services = services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        );
        async move {
            local(run_eval_run(&run_dir, plan, tasks, services))
                .await
                .expect("run");
            run_dir
        }
    };
    let reference_dir = closed_run("reference").await;
    let reference = local(regrade_eval_run(
        &RunDirLock::acquire(&reference_dir).unwrap(),
        fixture.tasks(),
        services(&faulting(), &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("reference regrade");
    assert!(reference.complete);
    assert_eq!(reference.counts.passed, 1, "the retry rescued alpha");
    let generation: Vec<_> = read_journal(&reference_dir.join("journal.1.jsonl"))
        .unwrap()
        .into_iter()
        .map(|record| record.event)
        .collect();
    assert!(
        generation.iter().any(|event| matches!(
            event,
            EvalJournalEvent::TrialRetry {
                verify_only: true,
                ..
            }
        )),
        "the regrade generation holds a verify-only retry: {generation:?}"
    );
    let reference_results = std::fs::read(reference_dir.join("results.jsonl")).unwrap();
    for crash_at in 0..generation.len() as u64 {
        let run_dir = closed_run(&format!("crash-{crash_at}")).await;
        let crashed = local(regrade_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            fixture.tasks(),
            services(
                &faulting(),
                &sessions,
                EvalRunHooks {
                    crash_after_record: Some(crash_at),
                    crash_before_finished: None,
                    fail_records_write: None,
                    fail_raw_write: None,
                    fail_raw_directory_sync: None,
                    ..Default::default()
                },
                policy(),
            ),
        ))
        .await;
        let continued = match &crashed {
            // Past the last record (Closed): the regrade already closed.
            Ok(outcome) => outcome.clone(),
            Err(error) => {
                assert!(matches!(error, EvalRunError::InjectedCrash), "{crashed:?}");
                pass_after_crash(
                    CrashPass::Regrade,
                    &run_dir,
                    &fixture,
                    &format!("regrade continued after record {crash_at}"),
                    || {
                        services(
                            &FakeContainerState::new(FakeScript::default()),
                            &sessions,
                            EvalRunHooks::default(),
                            policy(),
                        )
                    },
                )
                .await
            }
        };
        assert_eq!(continued.generation, 1, "crash after record {crash_at}");
        assert!(continued.complete, "crash after record {crash_at}");
        assert_eq!(
            continued.results_sha256, reference.results_sha256,
            "crash after record {crash_at}"
        );
        assert_eq!(
            std::fs::read(run_dir.join("results.jsonl")).unwrap(),
            reference_results,
            "crash after record {crash_at}"
        );
        assert!(
            !run_dir.join("journal.2.jsonl").exists(),
            "the continuation reused generation 1"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn metrics_cleanup_integrity_stop_keeps_closed_journal_unchanged() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    let journal = std::fs::read(run_dir.join("journal.jsonl")).unwrap();
    let results = std::fs::read(run_dir.join("results.jsonl")).unwrap();
    let metrics = run_dir.join("metrics/a.json");
    std::fs::remove_file(&metrics).unwrap();
    std::fs::create_dir(&metrics).unwrap();
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .unwrap_err();
    assert!(error.to_string().contains("MAY REMAIN STALE"), "{error}");
    assert_eq!(
        std::fs::read(run_dir.join("journal.jsonl")).unwrap(),
        journal
    );
    assert_eq!(
        std::fs::read(run_dir.join("results.jsonl")).unwrap(),
        results
    );
    assert!(!run_dir.join("journal.1.jsonl").exists());
    assert!(
        metrics.is_dir(),
        "cleanup never recursively removes an artifact directory"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn refused_metrics_do_not_block_close_and_closed_resume_repairs_them() {
    let fixture = Fixture::new(config(
        &["alpha"],
        &["a", "b"],
        serde_json::json!({"seed": 5, "concurrency": {"trials": 1}}),
    ));
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key = TrialKey {
        repetition: order[0].clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let crashed = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks {
                crash_after_record: Some(2),
                ..EvalRunHooks::default()
            },
            policy(),
        ),
    ))
    .await;
    assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
    let records_path = run_dir.join(key.directory().as_str()).join("records.jsonl");
    let original = std::fs::read(&records_path).unwrap();
    // A valid record object can be assembled, but its metrics projection refuses.
    std::fs::write(&records_path, b"{\"metrics\":null}\n").unwrap();
    std::fs::create_dir_all(run_dir.join("metrics")).unwrap();
    std::fs::write(run_dir.join("metrics/a.json"), b"stale canary").unwrap();
    let outcome = pass_after_crash(
        CrashPass::Resume,
        &run_dir,
        &fixture,
        "metrics is optional",
        || {
            services(
                &FakeContainerState::new(FakeScript::default()),
                &sessions,
                EvalRunHooks::default(),
                policy(),
            )
        },
    )
    .await;
    assert!(outcome.complete);
    assert_eq!(outcome.counts.passed, 2);
    assert!(!run_dir.join("metrics/a.json").exists());
    assert!(run_dir.join("metrics/b.json").is_file());
    assert!(matches!(
        journal_events(&run_dir).last(),
        Some(EvalJournalEvent::Closed { complete: true })
    ));
    let journal_before = std::fs::read(run_dir.join("journal.jsonl")).unwrap();
    std::fs::write(&records_path, &original).unwrap();
    let repaired = pass_after_crash(
        CrashPass::Resume,
        &run_dir,
        &fixture,
        "closed resume repairs metrics",
        || {
            services(
                &FakeContainerState::new(FakeScript::default()),
                &sessions,
                EvalRunHooks::default(),
                policy(),
            )
        },
    )
    .await;
    assert_eq!(repaired.results_sha256, outcome.results_sha256);
    assert_eq!(
        std::fs::read(run_dir.join("journal.jsonl")).unwrap(),
        journal_before
    );
    assert!(run_dir.join("metrics/a.json").is_file());
    assert!(!run_dir.join("journal.1.jsonl").exists());
    // Canonical record integrity remains mandatory, unlike metrics derivation.
    std::fs::write(&records_path, b"{torn\n").unwrap();
    let refused = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await;
    assert!(refused.is_err());
}

/// Final-review B2: a `records.jsonl` write that fails mid-file (a full
/// filesystem) leaves no torn file, so the run stays closable: the pass that
/// crashed right after journaling the failure resumes, retries the trial
/// and closes, and regrade then accepts the run.
#[tokio::test(flavor = "current_thread")]
async fn a_failed_records_write_leaves_the_run_closable() {
    let fixture = Fixture::new(config(
        &["alpha", "beta"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    ));
    let sessions = sessions(&[("alpha", GOLD), ("beta", GOLD)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key = TrialKey {
        repetition: order[0].clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    // One trial at a time: Opened (0), the first trial's Started (1) and
    // Finished (2).
    let crashed = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks {
                crash_after_record: Some(2),
                crash_before_finished: None,
                fail_records_write: Some(key.clone()),
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            },
            policy(),
        ),
    ))
    .await;
    assert!(
        matches!(crashed, Err(EvalRunError::InjectedCrash)),
        "{crashed:?}"
    );
    let events = journal_events(&run_dir);
    assert!(
        matches!(
            &events[2],
            EvalJournalEvent::TrialFinished {
                key: finished,
                classification: TrialClassification::InfrastructureFailed { .. },
                ..
            } if *finished == key
        ),
        "{events:?}"
    );
    let trial_dir = run_dir.join(key.directory().as_str());
    assert!(trial_dir.is_dir());
    let names: Vec<String> = std::fs::read_dir(&trial_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !names
            .iter()
            .any(|name| name == "records.jsonl" || name.starts_with(".aiperf-")),
        "the failed write left no file behind, torn or temporary: {names:?}"
    );
    let outcome = pass_after_crash(
        CrashPass::Resume,
        &run_dir,
        &fixture,
        "resume closes the run",
        || {
            services(
                &FakeContainerState::new(FakeScript::default()),
                &sessions,
                EvalRunHooks::default(),
                policy(),
            )
        },
    )
    .await;
    assert!(outcome.complete);
    assert_eq!(outcome.counts.passed, 2);
    let events = journal_events(&run_dir);
    assert!(matches!(
        events.last(),
        Some(EvalJournalEvent::Closed { complete: true })
    ));
    assert!(
        events.iter().any(|event| matches!(
            event,
            EvalJournalEvent::TrialStarted { key: started, verify_only: false }
                if started.repetition == key.repetition && started.trial_index == 1
        )),
        "the trial retried as a new trial: {events:?}"
    );
    let rows: Vec<Value> = std::fs::read_to_string(run_dir.join("records/a.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2, "one call per successful trial: {rows:?}");
    let metrics: Value =
        serde_json::from_slice(&std::fs::read(run_dir.join("metrics/a.json")).unwrap()).unwrap();
    assert_eq!(metrics["eval"]["calls"], 2);
    assert_eq!(metrics["eval"]["trials_with_records"], 2);
    assert_eq!(metrics["eval"]["trials_missing_records"], 1);
    let usage = &metrics["eval"]["usage"]["usage_prompt_tokens"];
    assert!(usage["total"].is_null());
    assert!(usage["known_total"].is_null());
    assert_eq!(usage["unknown_calls"], 2);
    assert!(metrics.get("time_to_first_token").is_none());
    for field in ["is_complete", "was_cancelled", "incomplete_reason"] {
        assert!(metrics.get(field).is_none(), "inapplicable status: {field}");
    }
    assert!(
        !rows
            .iter()
            .any(|row| row["task_id"] == key.repetition.task_id.as_str() && row["trial_index"] == 0),
        "the failed trial contributes no rows"
    );
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .expect("regrade accepts the closed run");
    assert_eq!(regraded.generation, 1);
    assert!(regraded.complete);
}

/// A verification-generation publication failure after the trial document
/// is durable keeps the retained-inputs truth on the worker's report: the
/// scheduler journals a verify-only retry and the agent never reruns. The
/// hook fails that trial's generation writes persistently, so the retry's
/// publication fails too and the trial's budget is spent.
#[tokio::test(flavor = "current_thread")]
async fn a_verification_publication_failure_retries_verify_only_not_the_agent() {
    let fixture = Fixture::new(config(
        &["alpha"],
        &["a"],
        serde_json::json!({ "retry": { "max_trials": 2 } }),
    ));
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key = TrialKey {
        repetition: order[0].clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    let outcome = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &state,
            &sessions,
            EvalRunHooks {
                fail_verification_write: Some(key.clone()),
                ..EvalRunHooks::default()
            },
            policy(),
        ),
    ))
    .await
    .expect("suite runs");
    assert!(
        !outcome.complete,
        "the persistent publication fault spends the trial's retry budget"
    );
    let log = state.log();
    assert_eq!(
        log.iter()
            .filter(|entry| entry.as_str() == "agent:alpha")
            .count(),
        1,
        "the agent never reran: {log:?}"
    );
    assert_eq!(
        log.iter()
            .filter(|entry| entry.as_str() == "verify:alpha")
            .count(),
        2,
        "both generations ran the verifier before publication failed: {log:?}"
    );
    let events = journal_events(&run_dir);
    assert!(
        events.iter().any(|event| matches!(
            event,
            EvalJournalEvent::TrialRetry {
                key: retried,
                verify_only: true,
                ..
            } if *retried == key
        )),
        "the publication failure journaled a verify-only retry: {events:?}"
    );
    assert!(
        !events.iter().any(|event| matches!(
            event,
            EvalJournalEvent::TrialStarted { key: started, verify_only: false }
                if started.repetition == key.repetition && started.trial_index == 1
        )),
        "no full agent rerun was admitted: {events:?}"
    );
    let trial_dir = run_dir.join(key.directory().as_str());
    assert!(
        trial_dir.join("trial.json").is_file(),
        "the trial document stayed durable"
    );
    assert!(
        !trial_dir.join("verify-0/verification.json").exists(),
        "the injected fault left no verification record"
    );
}

/// The raw-capture path sits off the request
/// route, so a `raw.jsonl` publish fault is the trial label's
/// `partial(write_failed)`, never an infrastructure failure — the run
/// completes, the score stands, and the fault's atomic publish leaves no
/// file (torn or temporary) that could be misread as complete.
#[tokio::test(flavor = "current_thread")]
async fn a_failed_raw_write_keeps_the_score_and_labels_partial() {
    assert_failed_raw_publish(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_raw_directory_sync_keeps_the_file_facts_and_score() {
    assert_failed_raw_publish(true).await;
}

async fn assert_failed_raw_publish(is_directory_sync: bool) {
    let mut config = config(
        &["alpha"],
        &["a"],
        serde_json::json!({ "seed": 5, "concurrency": { "trials": 1 } }),
    );
    config.capture = Some(crate::runs::scheduler::run_config::CaptureConfig { raw: Some(true) });
    config.validate().expect("capture.raw validates");
    let fixture = Fixture::new(config);
    let sessions = sessions(&[("alpha", GOLD)]);
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let (order, _) = trial_keys(&plan).unwrap();
    let key = TrialKey {
        repetition: order[0].clone(),
        trial_index: 0,
    };
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks {
                crash_after_record: None,
                crash_before_finished: None,
                fail_records_write: None,
                fail_raw_write: (!is_directory_sync).then(|| key.clone()),
                fail_raw_directory_sync: is_directory_sync.then(|| key.clone()),
                ..Default::default()
            },
            policy(),
        ),
    ))
    .await
    .expect("a raw-capture publish fault never fails the run");
    assert!(outcome.complete);
    assert_eq!(outcome.counts.passed, 1, "the score is kept");
    let events = journal_events(&run_dir);
    assert!(
        matches!(
            &events[2],
            EvalJournalEvent::TrialFinished {
                key: finished,
                classification: TrialClassification::Scored { .. },
                ..
            } if *finished == key
        ),
        "the trial journals Scored, untouched by the capture fault: {events:?}"
    );
    let trial_dir = run_dir.join(key.directory().as_str());
    let names: Vec<String> = std::fs::read_dir(&trial_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        names.iter().any(|name| name == "records.jsonl"),
        "the load-bearing artifact is intact: {names:?}"
    );
    assert!(
        !names.iter().any(|name| name.starts_with(".aiperf-"))
            && names.iter().any(|name| name == "raw.jsonl") == is_directory_sync,
        "the failed publish left no file behind, torn or temporary: {names:?}"
    );
    let document = super::trial_worker::read_trial_document(&trial_dir).expect("trial.json parses");
    let label = document
        .client_capture
        .expect("the client_capture label is present under capture.raw");
    assert!(matches!(
        label.plane,
        crate::capture::raw_capture::CapturePlane::Client
    ));
    assert_eq!(
        label.raw.status,
        crate::capture::raw_capture::RawArtifactStatus::Partial
    );
    assert_eq!(
        label.raw.partial_reasons,
        vec![
            if is_directory_sync {
                crate::capture::raw_capture::RawPartialReason::DirectorySyncFailed
            } else {
                crate::capture::raw_capture::RawPartialReason::WriteFailed
            },
            // Scripted calls have counters but no native records/trajectory;
            // their missing reconciliation evidence must be labelled honestly.
            crate::capture::raw_capture::RawPartialReason::ReconciliationMismatch,
        ]
    );
    if is_directory_sync {
        use sha2::Digest as _;
        let bytes = std::fs::read(trial_dir.join("raw.jsonl")).unwrap();
        assert_eq!(
            label.raw.digest,
            Some(format!("sha256:{:x}", sha2::Sha256::digest(&bytes)))
        );
        assert!(
            bytes.is_empty(),
            "the scripted session has no raw exchanges"
        );
    } else {
        assert!(label.raw.digest.is_none(), "no artifact, no digest");
    }
    assert_eq!(label.raw.rows, 0);
    assert!(matches!(
        label.raw_bytes,
        crate::capture::raw_capture::RawBytesArtifact::Absent
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn regrade_replays_artifacts_without_reusing_live_state_or_rerunning_agent() {
    let mut config = config(&["alpha", "beta"], &["a"], serde_json::json!({}));
    config.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
    let fixture = Fixture::new(config);
    let sessions = sessions(&[("alpha", GOLD), ("beta", GOLD)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("run");
    let agent_runs = state
        .log()
        .iter()
        .filter(|entry| entry.starts_with("agent:"))
        .count();
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("artifact-only regrade");
    assert_eq!(regraded.counts.scored, 2);
    // These synthetic tasks declare no artifacts: the fresh image's answer is
    // 41, not the live agent's 42. A zero grade proves verification really ran.
    assert_eq!(regraded.counts.passed, 0);
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|entry| entry.starts_with("agent:"))
            .count(),
        agent_runs
    );
}

#[test]
fn run_directory_lock_before_plan_uses_the_same_anchor_without_fabricating_a_plan() {
    let directory = tempfile::tempdir().unwrap();
    let guard = RunDirLock::acquire(directory.path()).unwrap();
    assert!(!directory.path().join("plan.json").exists());
    assert!(directory.path().join(".aiperf-run.lock").is_file());
    assert!(matches!(
        RunDirLock::acquire(directory.path()),
        Err(EvalRunError::Busy(_))
    ));
    std::fs::write(directory.path().join("plan.json"), b"{}").unwrap();
    assert!(matches!(
        RunDirLock::acquire(directory.path()),
        Err(EvalRunError::Busy(_))
    ));
    drop(guard);
    RunDirLock::acquire(directory.path()).unwrap();
}

#[test]
fn run_directory_lock_excludes_real_plan_only_writers_in_both_directions() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("plan.json");
    std::fs::write(&path, b"{}").unwrap();
    let plan_only = aiperf_core::fsio::artifact_file::open_no_follow(&path).unwrap();
    plan_only.try_lock().unwrap();
    assert!(matches!(
        RunDirLock::acquire(directory.path()),
        Err(EvalRunError::Busy(_))
    ));
    plan_only.unlock().unwrap();
    let guard = RunDirLock::acquire(directory.path()).unwrap();
    assert!(matches!(
        plan_only.try_lock(),
        Err(std::fs::TryLockError::WouldBlock)
    ));
    drop(guard);
    plan_only.try_lock().unwrap();
    plan_only.unlock().unwrap();
}

#[test]
fn run_directory_lock_partial_failure_releases_the_anchor_and_never_creates_root() {
    let directory = tempfile::tempdir().unwrap();
    let absent = directory.path().join("absent");
    assert!(RunDirLock::acquire(&absent).is_err());
    assert!(!absent.exists());
    let plan = directory.path().join("plan.json");
    std::fs::create_dir(&plan).unwrap();
    assert!(RunDirLock::acquire(directory.path()).is_err());
    std::fs::remove_dir(&plan).unwrap();
    RunDirLock::acquire(directory.path()).unwrap();
}

#[cfg(unix)]
#[test]
fn run_directory_lock_refuses_symlinked_nonregular_or_nonprivate_anchor() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let directory = tempfile::tempdir().unwrap();
    let anchor = directory.path().join(".aiperf-run.lock");
    let target = directory.path().join("untouched");
    std::fs::write(&target, b"original").unwrap();
    symlink(&target, &anchor).unwrap();
    assert!(RunDirLock::acquire(directory.path()).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), b"original");
    std::fs::remove_file(&anchor).unwrap();
    std::fs::create_dir(&anchor).unwrap();
    assert!(RunDirLock::acquire(directory.path()).is_err());
    std::fs::remove_dir(&anchor).unwrap();
    std::fs::write(&anchor, b"").unwrap();
    std::fs::set_permissions(&anchor, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(RunDirLock::acquire(directory.path()).is_err());
}

#[cfg(unix)]
#[test]
fn run_directory_lock_relative_parent_spelling_holds_the_same_anchor() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::create_dir(directory.path().join("walk")).unwrap();
    let root = directory.path().join("run");
    std::fs::create_dir(&root).unwrap();
    let mut relative = std::path::PathBuf::new();
    for component in std::env::current_dir().unwrap().components() {
        if matches!(component, std::path::Component::Normal(_)) {
            relative.push("..");
        }
    }
    relative.push(directory.path().strip_prefix("/").unwrap());
    relative.extend(["walk", "..", "run"]);
    let guard = RunDirLock::acquire(&relative).unwrap();
    assert!(matches!(
        RunDirLock::acquire(&root),
        Err(EvalRunError::Busy(_))
    ));
    drop(guard);
    RunDirLock::acquire(&root).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn run_directory_lock_releases_while_a_child_holds_the_open_file_description() {
    use std::io::{BufRead, Write};
    use std::os::fd::AsFd;
    use std::os::unix::fs::MetadataExt;

    const CHILD: &str = "AIPERF_TEST_LOCK_INHERITOR";
    const DEVICE: &str = "AIPERF_TEST_LOCK_INHERITOR_DEVICE";
    const INODE: &str = "AIPERF_TEST_LOCK_INHERITOR_INODE";
    const READY: &str = "aiperf-lock-inheritor-ready";
    if std::env::var(CHILD).as_deref() == Ok("1") {
        let inherited = std::fs::File::from(std::io::stdin().as_fd().try_clone_to_owned().unwrap());
        let metadata = inherited.metadata().unwrap();
        assert_eq!(metadata.dev().to_string(), std::env::var(DEVICE).unwrap());
        assert_eq!(metadata.ino().to_string(), std::env::var(INODE).unwrap());
        println!("\n{READY}");
        std::io::stdout().flush().unwrap();
        loop {
            std::thread::park();
        }
    }

    struct Holder(std::process::Child);
    impl Drop for Holder {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    for inherit_plan in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plan.json");
        std::fs::write(&path, b"{}").unwrap();
        let lock = RunDirLock::acquire(dir.path()).unwrap();
        // Stdio retains each guarded open description across exec. No parent
        // CLOEXEC flag changes, and cleanup runs even if an assertion panics.
        let inherited = if inherit_plan {
            lock.plan.as_ref().unwrap()
        } else {
            &lock.anchor
        };
        let metadata = inherited.metadata().unwrap();
        let mut holder = Holder(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    // libtest names are crate-relative; `module_path!()` would
                    // prepend `crate::`, so name the test directly.
                    "runs::scheduler::tests::run_directory_lock_releases_while_a_child_holds_the_open_file_description",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env(DEVICE, metadata.dev().to_string())
                .env(INODE, metadata.ino().to_string())
                .stdin(inherited.try_clone().unwrap())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut output = std::io::BufReader::new(holder.0.stdout.take().unwrap());
        let mut line = String::new();
        loop {
            assert_ne!(output.read_line(&mut line).unwrap(), 0, "{line}");
            if line.trim_end() == READY {
                break;
            }
            line.clear();
        }
        assert!(matches!(
            RunDirLock::acquire(dir.path()),
            Err(EvalRunError::Busy(_))
        ));
        drop(lock);
        assert!(holder.0.try_wait().unwrap().is_none());
        let next = RunDirLock::acquire(dir.path())
            .expect("dropping the pass must release its lock even with an inherited fd");
        assert!(
            holder.0.try_wait().unwrap().is_none(),
            "the inherited fd must remain alive through reacquisition"
        );
        // Reaping the old inheritor must not unlock a new pass's distinct OFD.
        drop(holder);
        assert!(matches!(
            RunDirLock::acquire(dir.path()),
            Err(EvalRunError::Busy(_))
        ));
        drop(next);
        RunDirLock::acquire(dir.path()).unwrap();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn suite_admission_marks_durable_opened_before_injected_crash() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let tasks = fixture.tasks();
    let root = fixture.run_dir("run");
    let admission = Arc::new(admission::EvalRunAdmission::new(&root).unwrap());
    let state = FakeContainerState::new(FakeScript::default());
    let mut services = services(
        &state,
        &sessions(&[("alpha", GOLD)]),
        EvalRunHooks {
            crash_after_record: Some(0),
            ..EvalRunHooks::default()
        },
        policy(),
    );
    services.admission = Some(admission.clone());
    let result = local(run_eval_run(&root, fixture.plan(&tasks), tasks, services)).await;
    assert!(matches!(result, Err(EvalRunError::InjectedCrash)));
    assert_eq!(
        admission.state().unwrap(),
        admission::EvalRunAdmissionState::Admitted
    );
    assert_eq!(
        journal::read_journal(&root.join("journal.jsonl"))
            .unwrap()
            .len(),
        1
    );
    assert!(state.log().is_empty());
    std::fs::remove_file(root.join("journal.jsonl")).unwrap();
    assert_eq!(
        admission.state().unwrap(),
        admission::EvalRunAdmissionState::Admitted
    );
    assert!(admission.prepare_before_eval_run_root().is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn suite_admission_distinguishes_provider_initialization_from_failed_opening() {
    #[derive(Debug)]
    struct InitializationFault {
        journal_collision: bool,
    }
    impl crate::execution::task_runtime::TaskMechanismSource for InitializationFault {
        fn initialize_run<'a>(
            &'a self,
            directory: &'a std::fs::File,
            _root: &'a Path,
            _: &'a Rc<dyn Clock>,
        ) -> crate::execution::task_runtime::LocalBoxFuture<
            'a,
            Result<(), crate::model::wire::task::runtime::TaskRuntimeError>,
        > {
            Box::pin(async move {
                if self.journal_collision {
                    #[cfg(unix)]
                    {
                        aiperf_core::fsio::artifact_file::write_create_new_at(
                            directory,
                            "journal.jsonl",
                            b"partial",
                        )
                        .unwrap();
                        Ok(())
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = directory;
                        Err(crate::model::wire::task::runtime::TaskRuntimeError::Unsupported)
                    }
                } else {
                    Err(crate::model::wire::task::runtime::TaskRuntimeError::Uncertain)
                }
            })
        }
        fn build(
            &self,
            _: &str,
            _: &Rc<dyn Clock>,
        ) -> Result<
            Rc<dyn crate::execution::task_runtime::TaskMechanism>,
            crate::model::wire::task::runtime::TaskRuntimeError,
        > {
            panic!("no worker may be admitted before durable Opened")
        }
    }
    for journal_collision in [false, true] {
        let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
        let tasks = fixture.tasks();
        let root = fixture.run_dir("run");
        let admission = Arc::new(admission::EvalRunAdmission::new(&root).unwrap());
        let state = FakeContainerState::new(FakeScript::default());
        let mut services = services(
            &state,
            &sessions(&[("alpha", GOLD)]),
            EvalRunHooks::default(),
            policy(),
        );
        services.admission = Some(admission.clone());
        services.provider =
            ProviderSelection::Task(Arc::new(InitializationFault { journal_collision }));
        assert!(
            local(run_eval_run(&root, fixture.plan(&tasks), tasks, services))
                .await
                .is_err()
        );
        assert!(state.log().is_empty());
        if journal_collision {
            assert_eq!(
                admission.state().unwrap(),
                admission::EvalRunAdmissionState::Opening
            );
            assert!(admission.prepare_before_eval_run_root().is_err());
            assert_eq!(
                std::fs::read(root.join("journal.jsonl")).unwrap(),
                b"partial"
            );
        } else {
            assert_eq!(
                admission.state().unwrap(),
                admission::EvalRunAdmissionState::BeforeEvalRun
            );
            admission.prepare_before_eval_run_root().unwrap();
            assert!(!root.join("journal.jsonl").exists());
        }
    }
}

/// A run directory takes one pass at a time; a
/// second resume or regrade while another process holds it fails fast and
/// touches nothing.
#[tokio::test(flavor = "current_thread")]
async fn a_held_run_directory_refuses_a_second_pass() {
    let fixture = Fixture::new(config(&["alpha", "beta"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD), ("beta", GOLD)]);
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let crashed = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks {
                crash_after_record: Some(2),
                crash_before_finished: None,
                fail_records_write: None,
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            },
            policy(),
        ),
    ))
    .await;
    assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
    let journal_before = std::fs::read(run_dir.join("journal.jsonl")).unwrap();
    // Another process's pass: a separate open file description holding the
    // exclusive lock, exactly what a live `eval run`/`resume` holds.
    let holder = std::fs::File::open(run_dir.join("plan.json")).unwrap();
    holder.lock().unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    for pass in ["resume", "regrade"] {
        let services = services(&state, &sessions, EvalRunHooks::default(), policy());
        // The pass takes the run-directory owner from its caller, so the
        // refusal happens where the caller takes it: a second pass cannot
        // obtain the owner while another process holds it.
        let error = match RunDirLock::acquire(&run_dir) {
            Ok(owner) => {
                let outcome = if pass == "resume" {
                    local(resume_eval_run(&owner, fixture.tasks(), services)).await
                } else {
                    local(regrade_eval_run(&owner, fixture.tasks(), services)).await
                };
                outcome.expect_err("refused")
            }
            Err(error) => error,
        };
        assert!(matches!(error, EvalRunError::Busy(_)), "{pass}: {error}");
        assert!(
            error.to_string().contains("another aiperf process holds"),
            "{pass}: {error}"
        );
    }
    assert!(state.log().is_empty(), "nothing was swept or provisioned");
    assert_eq!(
        std::fs::read(run_dir.join("journal.jsonl")).unwrap(),
        journal_before,
        "the journal was not touched"
    );
    // Once the holder exits (here: unlocks), the run resumes to completion.
    holder.unlock().unwrap();
    let resumed = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("resume");
    assert!(resumed.complete);
}

/// A held run directory is refused on the first pass. Linux diagnosis names
/// this process as the holder; other Unix hosts report the diagnostic limit.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn a_single_pass_refuses_a_held_run_directory_and_names_the_holder() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD)]);
    let state = FakeContainerState::new(FakeScript::default());
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    let outcome = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("run");
    assert!(outcome.complete);
    let holder = std::fs::File::open(run_dir.join("plan.json")).unwrap();
    holder.lock().unwrap();
    let calls = std::cell::Cell::new(0);
    let error = crash_pass_once(
        CrashPass::Resume,
        &run_dir,
        || {
            calls.set(calls.get() + 1);
            fixture.tasks_for_resume()
        },
        || services(&state, &sessions, EvalRunHooks::default(), policy()),
    )
    .await
    .expect_err("a held run directory is refused on the first pass");
    assert!(matches!(error, EvalRunError::Busy(_)), "{error}");
    assert_eq!(
        calls.get(),
        0,
        "a held run directory refuses before the caller binds any member"
    );
    let diagnosis = plan_lock_holders(&run_dir);
    #[cfg(target_os = "linux")]
    assert!(
        diagnosis
            .split_once(": ")
            .is_some_and(|(_, entries)| entries.split(" ; ").any(|entry| {
                let fields: Vec<_> = entry
                    .split_whitespace()
                    .filter(|field| *field != "->")
                    .collect();
                fields.get(4).and_then(|pid| pid.parse::<u32>().ok()) == Some(std::process::id())
            })),
        "the diagnosis names this process as the holder: {diagnosis}"
    );
    #[cfg(not(target_os = "linux"))]
    assert_eq!(
        diagnosis,
        "lock-holder diagnosis requires Linux /proc/locks"
    );
    holder.unlock().unwrap();
}

/// Source-contract SC-4: `resume` refuses a run that has regrade
/// generations, and `regrade` refuses a run that is not closed.
#[tokio::test(flavor = "current_thread")]
async fn resume_and_regrade_refuse_the_other_pass_s_runs() {
    let fixture = Fixture::new(config(&["alpha", "beta"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD), ("beta", GOLD)]);
    // An unclosed run cannot be regraded.
    let tasks = fixture.tasks();
    let crashed_dir = fixture.run_dir("crashed");
    let crashed = local(run_eval_run(
        &crashed_dir,
        fixture.plan(&tasks),
        tasks,
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks {
                crash_after_record: Some(2),
                crash_before_finished: None,
                fail_records_write: None,
                fail_raw_write: None,
                fail_raw_directory_sync: None,
                ..Default::default()
            },
            policy(),
        ),
    ))
    .await;
    assert!(matches!(crashed, Err(EvalRunError::InjectedCrash)));
    let journal_before = std::fs::read(crashed_dir.join("journal.jsonl")).unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    let error = local(regrade_eval_run(
        &RunDirLock::acquire(&crashed_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect_err("refused");
    assert!(
        error.to_string().contains("the run is not closed"),
        "{error}"
    );
    assert!(state.log().is_empty());
    assert!(!crashed_dir.join("journal.1.jsonl").exists());
    assert_eq!(
        std::fs::read(crashed_dir.join("journal.jsonl")).unwrap(),
        journal_before
    );
    // A regraded run is continued by regrade, never by resume.
    let tasks = fixture.tasks();
    let run_dir = fixture.run_dir("run");
    local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("run");
    local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("regrade");
    let regraded = std::fs::read(run_dir.join("journal.1.jsonl")).unwrap();
    let error = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect_err("refused");
    assert!(
        error
            .to_string()
            .contains("continue it with `aiperf eval regrade`"),
        "{error}"
    );
    assert_eq!(
        std::fs::read(run_dir.join("journal.1.jsonl")).unwrap(),
        regraded
    );
}

/// A member whose task authors `agent` / `verifier` phase networks.
fn task_on(name: &str, agent: PhaseNetwork, verifier: PhaseNetwork) -> BoundHarborTask {
    let mut task = task(name);
    task.manifest.agent_network = agent;
    task.manifest.verifier_network = verifier;
    task
}

/// The suite's one trial of `task` on profile `a`: its create log entries
/// and its verification document's sandbox labels.
async fn networks_of_one_attempt(
    egress: VerifierEgress,
    mut task: BoundHarborTask,
) -> (Vec<String>, Value) {
    let mut config = config(&["alpha"], &["a"], serde_json::json!({}));
    config.sandbox.as_mut().unwrap().verifier_egress = egress;
    let fixture = Fixture::new(config);
    // The fixture's plan binds its real lock: the custom task carries the
    // same lock digest or the plan's lock publication refuses.
    if let Some(digest) = &fixture.lock_sha256 {
        task.manifest.lock_sha256.clone_from(digest);
    }
    let tasks = BTreeMap::from([("alpha".to_owned(), task)]);
    let run_dir = fixture.run_dir("run");
    let state = FakeContainerState::new(FakeScript::default());
    let outcome = local(run_eval_run(
        &run_dir,
        fixture.plan(&tasks),
        tasks,
        services(
            &state,
            &sessions(&[("alpha", GOLD)]),
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .expect("suite runs");
    assert_eq!(outcome.counts.passed, 1);
    let creates = state
        .log()
        .into_iter()
        .filter(|entry| entry.starts_with("create:"))
        .collect();
    let verification: Value = serde_json::from_slice(
        &std::fs::read(run_dir.join("trials/a/alpha/rep-0/trial-0/verify-0/verification.json"))
            .unwrap(),
    )
    .unwrap();
    (creates, verification["sandbox"].clone())
}

#[tokio::test(flavor = "current_thread")]
async fn each_container_runs_its_phases_authored_network() {
    // Harbor's default: both phases public, on the provider's public bridge.
    let (creates, sandbox) = networks_of_one_attempt(
        VerifierEgress::Authored,
        task_on("alpha", PhaseNetwork::Public, PhaseNetwork::Public),
    )
    .await;
    assert_eq!(
        creates,
        [
            "create:alpha:aiperf-eval-public",
            "create:alpha:aiperf-eval-public"
        ]
    );
    assert_eq!(sandbox["agent_network"], "public");
    assert_eq!(sandbox["verifier_network"], "public");
    assert_eq!(sandbox["verifier_egress"], "authored");
    // A no-network task keeps `--network none` in both phases.
    let (creates, sandbox) = networks_of_one_attempt(
        VerifierEgress::Authored,
        task_on("alpha", PhaseNetwork::NoNetwork, PhaseNetwork::NoNetwork),
    )
    .await;
    assert_eq!(creates, ["create:alpha:none", "create:alpha:none"]);
    assert_eq!(sandbox["agent_network"], "no-network");
    assert_eq!(sandbox["verifier_network"], "no-network");
    // Per-phase authoring: the agent container and the fresh verifier
    // container each get their own phase's network.
    let (creates, _) = networks_of_one_attempt(
        VerifierEgress::Authored,
        task_on("alpha", PhaseNetwork::NoNetwork, PhaseNetwork::Public),
    )
    .await;
    assert_eq!(
        creates,
        ["create:alpha:none", "create:alpha:aiperf-eval-public"]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_operator_narrowed_verifier_runs_with_no_network() {
    for egress in [VerifierEgress::None, VerifierEgress::OfflinePrewarmed] {
        let (creates, sandbox) = networks_of_one_attempt(
            egress,
            task_on("alpha", PhaseNetwork::Public, PhaseNetwork::Public),
        )
        .await;
        assert_eq!(
            creates,
            ["create:alpha:aiperf-eval-public", "create:alpha:none"],
            "{egress:?}"
        );
        assert_eq!(sandbox["agent_network"], "public");
        assert_eq!(sandbox["verifier_network"], "no-network");
        assert_eq!(sandbox["verifier_egress"], egress.label());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn an_in_place_suite_that_would_switch_networks_is_refused_before_anything_runs() {
    // The operator narrowing a public verifier, and a task authoring
    // different agent and verifier networks: either way the in-place
    // verifier would need the agent container to change network.
    for (egress, agent, verifier) in [
        (
            VerifierEgress::None,
            PhaseNetwork::Public,
            PhaseNetwork::Public,
        ),
        (
            VerifierEgress::Authored,
            PhaseNetwork::Public,
            PhaseNetwork::NoNetwork,
        ),
        (
            VerifierEgress::Authored,
            PhaseNetwork::NoNetwork,
            PhaseNetwork::Public,
        ),
    ] {
        let mut config = config(&["alpha"], &["a"], serde_json::json!({}));
        let sandbox = config.sandbox.as_mut().unwrap();
        sandbox.verify = VerifyMode::InPlace;
        sandbox.verifier_egress = egress;
        let fixture = Fixture::new(config);
        let tasks = BTreeMap::from([("alpha".to_owned(), task_on("alpha", agent, verifier))]);
        let run_dir = fixture.run_dir("run");
        // Planning resolves the phase disclosure and refuses at plan time.
        let error = plan_document(fixture.config.clone(), &[&tasks["alpha"]])
            .expect_err("the network switch is refused while planning");
        assert!(matches!(&error, EvalRunError::Plan(reason) if reason.contains("in_place")));
        // A recorded plan can lack the disclosure; execution still retains its
        // independent pre-provisioning refusal for that shape.
        let mut old_config = fixture.config.clone();
        old_config.sandbox.as_mut().unwrap().verify = VerifyMode::Fresh;
        let mut old_plan = plan_document(old_config, &[&tasks["alpha"]]).unwrap();
        old_plan.config.sandbox.as_mut().unwrap().verify = VerifyMode::InPlace;
        old_plan.environment = None;
        let state = FakeContainerState::new(FakeScript::default());
        let error = local(run_eval_run(
            &run_dir,
            old_plan,
            tasks,
            services(
                &state,
                &sessions(&[("alpha", GOLD)]),
                EvalRunHooks::default(),
                policy(),
            ),
        ))
        .await
        .expect_err("refused");
        assert!(
            matches!(&error, EvalRunError::Plan(reason) if reason.contains("in_place")),
            "{egress:?} {agent:?} {verifier:?}: {error}"
        );
        assert!(!run_dir.exists(), "nothing was created");
        assert!(state.log().is_empty(), "nothing was provisioned");
    }
}

#[test]
fn auto_pools_follow_the_plan_formula() {
    let run = RunConfig::default();
    let pools = resolve_pools(
        &run,
        HostCapacity {
            cpu_millis: 64_000,
            memory_bytes: 1 << 40,
            max_trial_slots: None,
        },
    );
    assert_eq!(pools.trials, 24, "capped at 24");
    assert_eq!(pools.verifiers, 24);
    assert_eq!(pools.docker_ops, 8);
    let small = resolve_pools(
        &run,
        HostCapacity {
            cpu_millis: 8000,
            memory_bytes: 10 << 30,
            max_trial_slots: None,
        },
    );
    assert_eq!(small.trials, 2, "⌊10 GiB / 4 GiB⌋ = 2 < ⌊0.75·8⌋ = 6");
    let tiny = resolve_pools(
        &run,
        HostCapacity {
            cpu_millis: 1000,
            memory_bytes: 1 << 30,
            max_trial_slots: None,
        },
    );
    assert_eq!(tiny.trials, 1, "at least one");
}

#[test]
fn admitted_trial_capacity_caps_auto_pool_and_reports_the_binding() {
    let host = HostCapacity {
        cpu_millis: 64_000,
        memory_bytes: 1 << 40,
        max_trial_slots: Some(1),
    };
    let run = RunConfig::default();
    let pools = resolve_pools(&run, host);
    assert_eq!(pools.trials, 1);
    assert_eq!(pools.verifiers, 1);
    assert_eq!(
        pool_binding(PoolSize::Auto, pools.trials, host),
        "admitted trial capacity"
    );
    assert_eq!(
        pool_binding(PoolSize::Fixed(2), pools.trials, host),
        "admitted trial capacity"
    );
}

/// The admitted pod ceiling is a real lifecycle constraint, not just ledger
/// arithmetic: two fitting authored trials finish serially, while the frozen
/// run keeps their authored concurrency and the observation consumer sees the
/// actual admission width.
#[tokio::test(flavor = "current_thread")]
async fn admitted_trial_capacity_serializes_the_real_run_lifecycle() {
    use crate::model::observe::capability::CapabilityMap;
    use crate::model::observe::identity::{ObservationEpoch, RunIdentity};
    use crate::model::observe::reducer::{Projector, ProjectorClock};
    use crate::model::observe::sink::BoundedObservationQueue;
    use crate::model::wire::plan::ContainerResources;

    struct FixedProjectorClock;
    impl ProjectorClock for FixedProjectorClock {
        fn now_ns(&self) -> i64 {
            1
        }
    }

    let resources = ContainerResources {
        cpus: Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(0.25).unwrap()),
        memory_mb: Some(64),
    };
    let fixture = Fixture::new(config(
        &["a", "b"],
        &["p"],
        serde_json::json!({
            "concurrency": { "trials": 2, "verifiers": 2, "docker_ops": 2 }
        }),
    ));
    let mut tasks = fixture.tasks();
    for task in tasks.values_mut() {
        task.manifest.resources = Some(resources);
        let spec = crate::runs::trial::environment_spec(task, "fixture-image", "none");
        assert_eq!(spec.cpus, resources.cpus());
        assert_eq!(spec.memory_bytes, Some(64 * 1024 * 1024));
    }
    let plan = fixture.plan(&tasks);
    assert!(matches!(
        plan.config.run_or_default().concurrency.trials,
        PoolSize::Fixed(2)
    ));

    let state = FakeContainerState::new(FakeScript::default());
    let sink = Arc::new(BoundedObservationQueue::new());
    let epoch = ObservationEpoch(1);
    let observer = super::observe::ObservationAdapter::new(
        sink.clone(),
        "admitted-pod-capacity".to_owned(),
        epoch,
    );
    let mut observed = services(
        &state,
        &sessions(&[("a", GOLD), ("b", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    observed.host.max_trial_slots = Some(1);
    observed.progress = Some(Arc::new(observer));
    let run_dir = fixture.run_dir("admitted-pod-capacity");
    let outcome = local(run_eval_run(&run_dir, plan, tasks, observed))
        .await
        .unwrap();

    assert!(outcome.complete);
    assert_eq!(outcome.counts.repetitions, 2);
    assert_eq!(outcome.counts.scored, 2);
    assert_eq!(outcome.counts.passed, 2);
    assert_eq!(state.live_containers(), 0);
    let stored = read_plan(&run_dir).unwrap();
    assert!(matches!(
        stored.config.run_or_default().concurrency.trials,
        PoolSize::Fixed(2)
    ));
    let rows = results(&run_dir);
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row["reward"] == 1.0));

    let lifecycle: Vec<(&'static str, TrialKey)> = journal_events(&run_dir)
        .into_iter()
        .filter_map(|event| match event {
            EvalJournalEvent::TrialStarted { key, .. } => Some(("started", key)),
            EvalJournalEvent::TrialFinished { key, .. } => Some(("finished", key)),
            _ => None,
        })
        .collect();
    assert_eq!(lifecycle.len(), 4, "{lifecycle:?}");
    assert_eq!(lifecycle[0].0, "started");
    assert_eq!(lifecycle[1].0, "finished");
    assert_eq!(lifecycle[2].0, "started");
    assert_eq!(lifecycle[3].0, "finished");
    assert_eq!(lifecycle[0].1, lifecycle[1].1);
    assert_eq!(lifecycle[2].1, lifecycle[3].1);
    assert_ne!(
        lifecycle[0].1.repetition.task_id, lifecycle[2].1.repetition.task_id,
        "the second task must not start before the first terminal and cleanup"
    );

    let mut projector = Projector::new(
        RunIdentity {
            run_id: "admitted-pod-capacity".to_owned(),
            deployment: None,
        },
        epoch,
        CapabilityMap::default(),
        Arc::new(FixedProjectorClock),
    )
    .unwrap();
    for envelope in sink.drain() {
        let _ = projector.apply(&envelope).unwrap();
    }
    let raw_snapshot = serde_json::to_value(projector.snapshot()).unwrap();
    assert_eq!(raw_snapshot["admission_concurrency"], 1);
}

/// `auto` pools size from the host's real memory on both supported hosts
/// (Linux `MemTotal`, macOS `hw.memsize`), never the one-trial fallback.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn host_capacity_reads_physical_memory() {
    let memory = super::physical_memory_bytes().expect("physical memory is readable");
    assert!(memory >= 256 << 20, "{memory} bytes");
    assert_eq!(HostCapacity::detect().memory_bytes, memory);
}

/// The minimal scheduler sequence: a retry's start is interrupted and the
/// resumed pass supersedes it (scheduler.rs `initial_work`: verify-only on
/// the same key with a clean frozen patch, else a full rerun at the next
/// ordinal). The observer must accept every journal the authority writes.
#[test]
fn progress_state_accepts_a_resumed_retry_start() {
    use aiperf_core::model::agent::stop::InfrastructureCause;
    let trial = crate::model::wire::trial::identity::RepetitionKey {
        endpoint_profile_id: "p".into(),
        task_id: "t".into(),
        repetition_index: 0,
    };
    let key = |trial_index| TrialKey {
        repetition: trial.clone(),
        trial_index,
    };
    let infra = TrialClassification::InfrastructureFailed {
        cause: InfrastructureCause::ContainerLost,
        trials: 1,
    };
    let opened = EvalJournalEvent::Opened {
        schema: crate::model::wire::journal::JOURNAL_SCHEMA.into(),
        generation: 0,
        plan_digest: "d".repeat(64),
        comparability_key: "c".repeat(64),
        aiperf: "probe".into(),
    };
    let mut refusals = Vec::new();
    for (verify_only, retried_index, resumed_index) in [(true, 0_u32, 0_u32), (false, 1, 2)] {
        let mut state = progress::ProgressState::new(std::slice::from_ref(&trial));
        let events = [
            opened.clone(),
            EvalJournalEvent::TrialStarted {
                key: key(0),
                verify_only: false,
            },
            EvalJournalEvent::TrialFinished {
                key: key(0),
                classification: infra,
                reward: None,
                record: crate::model::wire::trial::identity::RunRelativePath::new(
                    "trials/p/t/verification.json",
                )
                .unwrap(),
                trajectory_sha256: None,
                stop: Some(AgentStopReason::Submitted),
                frozen_patch: verify_only,
                session_retire_errors: 0,
            },
            EvalJournalEvent::TrialRetry {
                key: key(0),
                cause: crate::model::wire::retry::RetryCause::Infrastructure {
                    cause: InfrastructureCause::ContainerLost,
                },
                verify_only,
            },
            EvalJournalEvent::TrialStarted {
                key: key(retried_index),
                verify_only,
            },
            EvalJournalEvent::TrialStarted {
                key: key(resumed_index),
                verify_only,
            },
        ];
        for (seq, event) in events.iter().enumerate() {
            if let Err(error) = state.apply(event) {
                eprintln!("PROBE verify_only={verify_only} seq={seq} refused {event:?}: {error}");
                refusals.push((verify_only, seq));
                break;
            }
        }
    }
    assert!(
        refusals.is_empty(),
        "resumed retry starts refused: {refusals:?}"
    );
}

/// Generation 0: every crash point of a run whose trial takes a verify-only
/// (frozen patch) or full (no patch) retry, resumed and closed. `eval status`
/// must read every closed journal and agree with the authority's counts.
#[tokio::test(flavor = "current_thread")]
async fn progress_status_reads_every_resumed_retry_crash_point() {
    let mut failures = Vec::new();
    for (mode, op) in [
        ("verify", FakeOperation::Verifier),
        ("full", FakeOperation::Create),
    ] {
        let fixture = Fixture::new_scratch(config(
            &["alpha"],
            &["a"],
            serde_json::json!({ "retry": { "max_trials": 2 } }),
        ));
        let sessions = sessions(&[("alpha", GOLD)]);
        let faulting = || {
            FakeContainerState::new(FakeScript {
                faults: vec![FakeFault {
                    task: "alpha".to_owned(),
                    op,
                    times: 1,
                }],
                ..FakeScript::default()
            })
        };
        let reference_dir = fixture.run_dir(&format!("probe-{mode}-reference"));
        local(run_eval_run(
            &reference_dir,
            fixture.plan(&fixture.tasks()),
            fixture.tasks(),
            services(&faulting(), &sessions, EvalRunHooks::default(), policy()),
        ))
        .await
        .expect("reference");
        let reference = journal_events(&reference_dir);
        eprintln!("PROBE {mode} reference journal: {reference:?}");
        for crash_at in 0..reference.len() as u64 {
            let run_dir = fixture.run_dir(&format!("probe-{mode}-crash-{crash_at}"));
            let crashed = local(run_eval_run(
                &run_dir,
                fixture.plan(&fixture.tasks()),
                fixture.tasks(),
                services(
                    &faulting(),
                    &sessions,
                    EvalRunHooks {
                        crash_after_record: Some(crash_at),
                        ..EvalRunHooks::default()
                    },
                    policy(),
                ),
            ))
            .await;
            let outcome = match crashed {
                Ok(outcome) => outcome,
                Err(error) => {
                    assert!(matches!(error, EvalRunError::InjectedCrash), "{error:?}");
                    let interrupted = progress::read_status(&run_dir).expect("interrupted status");
                    if matches!(
                        reference[crash_at as usize],
                        EvalJournalEvent::TrialFinished {
                            classification: TrialClassification::InfrastructureFailed { .. },
                            ..
                        }
                    ) {
                        // The interruption may precede the durable retry decision.
                        assert_eq!(interrupted.progress.counts.infrastructure_failed, 1);
                        assert_eq!(interrupted.progress.pending_repetitions, 0);
                        assert_eq!(interrupted.progress.finished_repetitions, 1);
                    }
                    pass_after_crash(
                        CrashPass::Resume,
                        &run_dir,
                        &fixture,
                        &format!("probe {mode} resume after record {crash_at}"),
                        || {
                            services(
                                &FakeContainerState::new(FakeScript::default()),
                                &sessions,
                                EvalRunHooks::default(),
                                policy(),
                            )
                        },
                    )
                    .await
                }
            };
            match progress::read_status(&run_dir) {
                Ok(status) if status.progress.counts == outcome.counts => {}
                other => {
                    eprintln!(
                        "PROBE FAIL {mode} crash_at={crash_at} status={other:?} authority={:?} journal={:?}",
                        outcome.counts,
                        journal_events(&run_dir)
                    );
                    failures.push((mode, crash_at));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "eval status refused or miscounted resumed journals: {failures:?}"
    );
}

/// Regrade generation: every crash point of a regrade with a verify-only
/// retry, continued and closed, must stay readable by `eval status`.
#[tokio::test(flavor = "current_thread")]
async fn progress_status_reads_every_continued_regrade_crash_point() {
    let fixture = Fixture::new_scratch(config(&["alpha", "beta"], &["a"], serde_json::json!({})));
    let sessions = sessions(&[("alpha", GOLD), ("beta", WRONG)]);
    let faulting = || {
        FakeContainerState::new(FakeScript {
            faults: vec![FakeFault {
                task: "alpha".to_owned(),
                op: FakeOperation::Verifier,
                times: 1,
            }],
            ..FakeScript::default()
        })
    };
    let closed_run = |name: &str| {
        let run_dir = fixture.run_dir(name);
        let tasks = fixture.tasks();
        let plan = fixture.plan(&tasks);
        let services = services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        );
        async move {
            local(run_eval_run(&run_dir, plan, tasks, services))
                .await
                .expect("run");
            run_dir
        }
    };
    let reference_dir = closed_run("probe-regrade-reference").await;
    local(regrade_eval_run(
        &RunDirLock::acquire(&reference_dir).unwrap(),
        fixture.tasks(),
        services(&faulting(), &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .expect("reference regrade");
    let generation = read_journal(&reference_dir.join("journal.1.jsonl")).unwrap();
    eprintln!(
        "PROBE regrade reference generation: {:?}",
        generation
            .iter()
            .map(|record| &record.event)
            .collect::<Vec<_>>()
    );
    let mut failures = Vec::new();
    for crash_at in 0..generation.len() as u64 {
        let run_dir = closed_run(&format!("probe-regrade-crash-{crash_at}")).await;
        let crashed = local(regrade_eval_run(
            &RunDirLock::acquire(&run_dir).unwrap(),
            fixture.tasks(),
            services(
                &faulting(),
                &sessions,
                EvalRunHooks {
                    crash_after_record: Some(crash_at),
                    ..EvalRunHooks::default()
                },
                policy(),
            ),
        ))
        .await;
        let outcome = match &crashed {
            Ok(outcome) => outcome.clone(),
            Err(error) => {
                assert!(matches!(error, EvalRunError::InjectedCrash), "{crashed:?}");
                pass_after_crash(
                    CrashPass::Regrade,
                    &run_dir,
                    &fixture,
                    &format!("probe regrade continued after record {crash_at}"),
                    || {
                        services(
                            &FakeContainerState::new(FakeScript::default()),
                            &sessions,
                            EvalRunHooks::default(),
                            policy(),
                        )
                    },
                )
                .await
            }
        };
        match progress::read_status(&run_dir) {
            Ok(status) if status.progress.counts == outcome.counts => {}
            other => {
                eprintln!(
                    "PROBE FAIL regrade crash_at={crash_at} status={other:?} authority={:?}",
                    outcome.counts
                );
                failures.push(crash_at);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "eval status refused or miscounted continued regrades: {failures:?}"
    );
}

#[test]
fn trial_resources_reserve_the_dimensionwise_peak_after_independent_defaults() {
    use crate::model::wire::plan::ContainerResources;
    use aiperf_core::host_probe::cpu::CpuLimit;
    fn resources(cpus: Option<f64>, memory_mb: Option<u64>) -> ContainerResources {
        ContainerResources {
            cpus: cpus.map(|cpus| CpuLimit::try_from(cpus).unwrap()),
            memory_mb,
        }
    }
    fn verifier(
        resources: Option<ContainerResources>,
    ) -> crate::execution::task::harbor::BoundVerifierEnvironment {
        crate::execution::task::harbor::BoundVerifierEnvironment::new(
            crate::model::wire::plan::ImageSource::prebuilt("grader:fixture".to_owned())
                .expect("prebuilt reference"),
            ArtifactDigest::from_bytes(b"verifier"),
            None,
            None,
            resources,
        )
    }
    fn member() -> BoundHarborTask {
        task("member")
    }
    // The agent's CPU and the verifier's memory each dominate their dimension.
    let mut bound = member();
    bound.manifest.resources = Some(resources(Some(4.0), Some(1024)));
    bound.verifier = Some(verifier(Some(resources(Some(0.5), Some(8192)))));
    let request = trial_resources(&bound);
    assert_eq!(request.cpu_millis, 4000);
    assert_eq!(request.memory_bytes, 8192 * 1024 * 1024);
    // The reverse split peaks the other way; nothing is summed or borrowed.
    let mut bound = member();
    bound.manifest.resources = Some(resources(Some(0.25), Some(8192)));
    bound.verifier = Some(verifier(Some(resources(Some(2.0), Some(1024)))));
    let request = trial_resources(&bound);
    assert_eq!(request.cpu_millis, 2000);
    assert_eq!(request.memory_bytes, 8192 * 1024 * 1024);
    // Absent verifier dimensions take their own defaults, never the agent's
    // smaller explicit values.
    let mut bound = member();
    bound.manifest.resources = Some(resources(Some(0.5), Some(512)));
    bound.verifier = Some(verifier(Some(resources(None, None))));
    let request = trial_resources(&bound);
    assert_eq!(request.cpu_millis, DEFAULT_TRIAL_CPU_MILLIS);
    assert_eq!(request.memory_bytes, DEFAULT_TRIAL_MEMORY_BYTES);
    // Without a separate verifier the agent's exact reservation stands alone,
    // including a fractional CPU quantity.
    let mut bound = member();
    bound.manifest.resources = Some(resources(Some(0.0001), None));
    let request = trial_resources(&bound);
    assert_eq!(request.cpu_millis, 1);
    assert_eq!(request.memory_bytes, DEFAULT_TRIAL_MEMORY_BYTES);
}

#[test]
fn verification_transfer_evidence_is_optional_and_does_not_mint_capture_authority() {
    use crate::model::wire::artifact_transfer::{ArtifactTransferCause, ArtifactTransferIssue};
    use crate::model::wire::trial::identity::RepetitionKey;
    use crate::model::wire::trial::record::VerifyRecord;
    use crate::model::wire::trial::record::classification::classify_execution;
    use trial_worker::VerificationDocument;

    let key = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "member".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    let verification = VerifyRecord::NotRun {};
    let (classification, reward) = classify_execution(None, &verification, None);
    let issues = [ArtifactTransferIssue::Unavailable {
        ordinal: 2,
        cause: ArtifactTransferCause::HostAuthorityBoundary,
    }];
    let mut document = VerificationDocument {
        program: None,
        agent_failure: None,
        playback: None,
        verification_authority: None,
        schema: crate::model::core::TRIAL_SCHEMA,
        key: &key,
        generation: 0,
        verification: &verification,
        report: None,
        classification,
        reward,
        sandbox: serde_json::json!({}),
        teardown_errors: &[],
        artifacts: Vec::new(),
        artifact_transfer: None,
        provision_diagnostic: None,
    };
    let recorded_shape = serde_json::to_value(&document).unwrap();
    assert!(recorded_shape.get("artifact_transfer").is_none());
    // No diagnostic write, no link: the document never claims evidence that
    // was not persisted. When a diagnostic was persisted, the document links
    // it by its fixed leaf name only — never the task-private content.
    assert!(recorded_shape.get("provision_diagnostic").is_none());
    document.provision_diagnostic =
        Some(crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE);
    let linked = serde_json::to_value(&document).unwrap();
    assert_eq!(
        linked["provision_diagnostic"],
        serde_json::json!("provision-diagnostic.txt")
    );
    document.provision_diagnostic = None;
    document.artifact_transfer = Some(&issues);
    let annotated = serde_json::to_value(&document).unwrap();
    assert_eq!(
        annotated["artifact_transfer"],
        serde_json::json!([{
            "status": "unavailable",
            "ordinal": 2,
            "cause": "host_authority_boundary"
        }])
    );
    assert!(annotated.get("artifact_capture").is_none());
}

#[cfg(unix)]
#[test]
fn run_directory_lock_retains_original_directory_after_replacement() {
    for has_plan in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        if has_plan {
            std::fs::write(directory.path().join("plan.json"), b"{}").unwrap();
        }
        let guard = RunDirLock::acquire(directory.path()).unwrap();
        let label = guard.root().to_owned();
        let relocation = tempfile::tempdir().unwrap();
        let held = relocation.path().join("original-run");
        std::fs::rename(directory.path(), &held).unwrap();
        std::fs::create_dir(directory.path()).unwrap();
        if has_plan {
            std::fs::write(directory.path().join("plan.json"), b"{}").unwrap();
        }
        assert_eq!(guard.root(), label.as_path());
        aiperf_core::fsio::artifact_file::write_create_new_at(
            guard.directory().unwrap(),
            "proof",
            b"original",
        )
        .unwrap();
        assert_eq!(std::fs::read(held.join("proof")).unwrap(), b"original");
        assert!(!directory.path().join("proof").exists());
        assert!(matches!(
            RunDirLock::acquire(&held),
            Err(EvalRunError::Busy(_))
        ));
        let replacement = RunDirLock::acquire(directory.path()).unwrap();
        drop(replacement);
        if has_plan {
            let plan_only =
                aiperf_core::fsio::artifact_file::open_no_follow(&held.join("plan.json")).unwrap();
            assert!(matches!(
                plan_only.try_lock(),
                Err(std::fs::TryLockError::WouldBlock)
            ));
            let other = aiperf_core::fsio::artifact_file::open_no_follow(
                &directory.path().join("plan.json"),
            )
            .unwrap();
            other.try_lock().unwrap();
            other.unlock().unwrap();
        }
        drop(guard);
        RunDirLock::acquire(&held).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn run_directory_lock_preserves_operator_root_alias() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("run");
    std::fs::create_dir(&root).unwrap();
    let alias = directory.path().join("alias");
    std::os::unix::fs::symlink(&root, &alias).unwrap();
    let guard = RunDirLock::acquire(&alias).unwrap();
    assert_eq!(guard.root(), std::path::absolute(&alias).unwrap().as_path());
    assert!(guard.directory().unwrap().metadata().unwrap().is_dir());
    assert!(matches!(
        RunDirLock::acquire(&root),
        Err(EvalRunError::Busy(_))
    ));
    drop(guard);
    RunDirLock::acquire(&root).unwrap();
}
