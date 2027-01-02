// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Binding-contract tests: integrity, journal sealing, admission, restoration.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::model::report::classification::TrialClassification;
use crate::model::report::vocabulary::Authority;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::StoppedEvent;
use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ToolCallId;
use bytes::Bytes;
use uuid::Uuid;

use super::*;
use crate::capture::run_config::EvalRunConfig;
use crate::runs::journal::EvalJournal;
use crate::source::import::{acquire_dataset_lock, resolve_metadata_lock};

use crate::execution::task::harbor::BoundHarborTask;
use crate::model::core::TRIAL_SCHEMA;
use crate::model::wire::import::{HarborDatasetLockV1, HarborDatasetSourceLimits};
use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::scheduler::plan::EvalRunPlanDocument;
use crate::runs::scheduler::plan_document;
use crate::runs::scheduler::trial_worker::TrialDocument;

const TASK_URL: &str = "https://example.invalid/replay-fixture/tasks.git";

#[test]
fn program_observations_never_mint_replay_membership_or_trajectory_seals() {
    use crate::model::wire::artifact_capture::{ArtifactCaptureFileIdentity, ArtifactCaptureSeal};
    use crate::model::wire::fresh_replay::StepInputSeal;
    use crate::model::wire::step::identity::{
        StepClosure, StepClosureRecord, StepKey, StepSealRecord,
    };
    use crate::runs::journal::EvalJournalRecord;
    let key = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".into(),
            task_id: "t".into(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    let step = StepKey {
        attempt: key.clone(),
        plan_digest: "a".repeat(64),
        ordinal: 0,
    };
    let file = ArtifactCaptureFileIdentity {
        length: 0,
        sha256: [0; 32],
    };
    let events = [
        EvalJournalEvent::StepAgentRecorded {
            step: step.clone(),
            record: step.session_record_path().unwrap(),
        },
        EvalJournalEvent::StepSealed {
            seal: StepSealRecord::new(
                step.clone(),
                "one".into(),
                StepInputSeal {
                    artifacts: ArtifactCaptureSeal {
                        version: 1,
                        artifacts: 0,
                        members: 0,
                        descriptor: file.clone(),
                        payloads: file.clone(),
                        names: file,
                    },
                    fresh_replay: None,
                },
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"verifier"),
            ),
        },
        EvalJournalEvent::StepClosed {
            closure: StepClosureRecord::new(
                step,
                crate::model::wire::trial::identity::RunRelativePath::new(
                    "trials/p/t/rep-0/trial-0/verify-0/verification.json",
                )
                .unwrap(),
                Some(1.0),
                StepClosure::Closed {},
            ),
        },
    ];
    let mut membership = TrialMembership::default();
    for event in &events {
        assert!(
            membership
                .fold(&[EvalJournalRecord {
                    seq: 0,
                    at_ns: 0,
                    event: event.clone()
                }])
                .is_err()
        );
        assert!(membership.states.is_empty());
    }
    membership
        .fold(&[EvalJournalRecord {
            seq: 0,
            at_ns: 0,
            event: EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
        }])
        .unwrap();
    for (seq, event) in events.into_iter().enumerate() {
        membership
            .fold(&[EvalJournalRecord {
                seq: seq as u64 + 1,
                at_ns: 0,
                event,
            }])
            .unwrap();
    }
    assert_eq!(membership.order.as_slice(), std::slice::from_ref(&key));
    let parent = &membership.states[&key];
    assert!(parent.seal.is_none());
    assert!(!parent.finished);
    assert!(!parent.verify_pending);
}

fn git(root: &Path, args: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "fixture Git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

/// One real locked member over a local repository, so restoration re-acquires
/// exactly what the run bound.
struct Fixture {
    root: tempfile::TempDir,
    lock: HarborDatasetLockV1,
    imported: Vec<crate::source::import::ImportedTask>,
    repository: PathBuf,
}

impl Fixture {
    fn new(names: &[&str]) -> Self {
        Self::with_labels(names, names)
    }

    fn with_labels(names: &[&str], labels: &[&str]) -> Self {
        assert_eq!(names.len(), labels.len());
        let root = tempfile::tempdir().unwrap();
        let repository = root.path().join("repository");
        std::fs::create_dir(&repository).unwrap();
        git(&repository, &["init", "--quiet", "--object-format=sha1"]);
        for name in names {
            let task = if *name == "." {
                repository.clone()
            } else {
                repository.join("tasks").join(name)
            };
            std::fs::create_dir_all(task.join("environment")).unwrap();
            std::fs::create_dir_all(task.join("tests")).unwrap();
            std::fs::write(
                task.join("task.toml"),
                "schema_version = '1.0'\n[agent]\ntimeout_sec = 30\n[verifier]\ntimeout_sec = 30\n[environment]\nworkdir = '/testbed'\ncpus = 1\nmemory_mb = 512\nallow_internet = false\n",
            )
            .unwrap();
            std::fs::write(task.join("instruction.md"), format!("fix {name}\n")).unwrap();
            std::fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").unwrap();
            std::fs::write(task.join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        }
        git(&repository, &["add", "."]);
        git(
            &repository,
            &[
                "-c",
                "user.name=Replay Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "-m",
                "replay binding fixture",
            ],
        );
        let revision = git(&repository, &["rev-parse", "HEAD"]);
        let members: Vec<serde_json::Value> = names
            .iter()
            .zip(labels)
            .map(|(name, label)| {
                serde_json::json!({
                    "name": label, "git_url": TASK_URL, "git_commit_id": revision,
                    "path": if *name == "." { ".".to_owned() } else { format!("tasks/{name}") }
                })
            })
            .collect();
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name": "replay-fixture", "version": "1.0", "description": "fixture",
            "tasks": members
        }]))
        .unwrap();
        let metadata = resolve_metadata_lock(
            &registry,
            "https://example.invalid/replay-fixture/registry.git",
            &"a".repeat(40),
            "replay-fixture",
            "1.0",
        )
        .unwrap();
        let (lock, imported) = acquire_dataset_lock(
            metadata,
            &std::collections::HashMap::from([(
                TASK_URL.to_owned(),
                repository.to_string_lossy().into_owned(),
            )]),
            &crate::source::import::NativeSourceAcquirer,
            HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            },
        )
        .unwrap();
        Self {
            root,
            lock,
            imported,
            repository,
        }
    }

    fn bound_tasks(&self, names: &[&str]) -> BTreeMap<u32, BoundHarborTask> {
        let selection = self
            .lock
            .select(
                &names
                    .iter()
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>(),
                None,
            )
            .unwrap();
        selection
            .ordinals()
            .iter()
            .map(|ordinal| {
                let task = BoundHarborTask::bind(
                    &self.imported[*ordinal as usize],
                    &self.lock,
                    &selection,
                    *ordinal,
                )
                .unwrap();
                (task.manifest.ordinal, task)
            })
            .collect()
    }

    fn config(&self, names: &[&str]) -> EvalRunConfig {
        let config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {
                "kind": "harbor",
                "lock": self.root.path().join("source.lock.json"),
                "repositories": { TASK_URL: self.repository },
                "max_source_bytes": 1048576,
                "max_source_entries": 100,
                "tasks": names,
            },
            "endpoint_profiles": {
                "p": { "urls": ["http://127.0.0.1:9/v1"], "model": "m", "streaming": true }
            },
            "agent": {
                "kind": "native", "preset": "aiperf-shell-v1",
                "limits": { "model_calls": 8, "wall_time_seconds": 600.0 },
                "sampling": { "temperature": 0.0, "max_output_tokens": 64 }
            },
            "sandbox": { "verifier_egress": "none" },
            "run": { "seed": 7, "concurrency": { "trials": 1 } }
        }))
        .unwrap();
        config.validate().unwrap();
        config
    }
}

fn key(task: &str) -> TrialKey {
    TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: task.to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    }
}

fn record(seq: u64, at_ns: i64, event: TrajectoryEvent) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns,
        event,
    }
}

fn blob(seq: u32, payload: &'static [u8]) -> Blob {
    Blob::stored(seq, Bytes::from_static(payload))
}

fn fixture_trajectory() -> Vec<TrajectoryRecord> {
    vec![
        record(
            0,
            1_000,
            TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: vec![blob(0, br#"{"role":"user","content":"fix alpha"}"#)],
                policy_records: Vec::new(),
                tools: None,
                sampling: blob(1, br#"{"temperature":0.0}"#),
                max_output_tokens: Some(16),
            }),
        ),
        record(
            1,
            2_000,
            TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: blob(2, br#"{"role":"assistant","content":""}"#),
                tool_calls: vec![],
                finish: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 3,
                    cached_prompt_tokens: 0,
                    completion_tokens: 2,
                },
                record_uuid: Uuid::nil(),
            }),
        ),
        record(
            2,
            3_000,
            TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: ToolCallId::new("c0.0").unwrap(),
                tool: "bash".to_owned(),
                args: blob(3, br#"{"command":"true"}"#),
            }),
        ),
        record(
            3,
            4_000,
            TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: ToolCallId::new("c0.0").unwrap(),
                termination: aiperf_core::model::agent::tool::ToolTermination::Exited { code: 0 },
                output: blob(4, b""),
                raw_output_bytes: 0,
                duration_ns: 1_000,
            }),
        ),
        record(
            4,
            5_000,
            TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop: AgentStopReason::Submitted,
                ledger: AgentTimeLedger::default(),
                counters: AgentCounters::default(),
            })),
        ),
    ]
}

fn write_trajectory(trial_dir: &Path, records: &[TrajectoryRecord]) -> String {
    std::fs::create_dir_all(trial_dir).unwrap();
    let mut bytes = Vec::new();
    for record in records {
        bytes.extend_from_slice(&serde_json::to_vec(record).unwrap());
        bytes.push(b'\n');
    }
    std::fs::write(trial_dir.join("trajectory.jsonl"), &bytes).unwrap();
    format!("{:x}", sha2::Sha256::digest(&bytes))
}

fn write_trial_document(trial_dir: &Path, key: &TrialKey, image_id: Option<&str>) {
    let document = TrialDocument {
        verification_authority: None,
        schema: TRIAL_SCHEMA.to_owned(),
        key: key.clone(),
        image_id: image_id.map(str::to_owned),
        image_emulation: None,
        effective_workdir: None,
        selected_verifier_image_id: None,
        verifier_image_id: None,
        artifacts: None,
        base_commit: None,
        base_tree: None,
        agent: None,
        patch: None,
        token_source: None,
        clock: None,
        client_capture: None,
        external_agent: None,
        provider_setup: None,
    };
    std::fs::write(
        trial_dir.join("trial.json"),
        serde_json::to_vec_pretty(&document).unwrap(),
    )
    .unwrap();
}

/// A run directory carrying the unconditional artifacts plus a configurable
/// journal and trial set.
struct RunFixture {
    root: tempfile::TempDir,
    plan: EvalRunPlanDocument,
    clock: Rc<dyn Clock>,
}

impl RunFixture {
    fn new(names: &[&str]) -> (Self, Fixture) {
        Self::with_config(names, |_| {})
    }

    fn with_config(names: &[&str], configure: impl FnOnce(&mut EvalRunConfig)) -> (Self, Fixture) {
        let fixture = Fixture::new(names);
        let mut config = fixture.config(names);
        configure(&mut config);
        config.validate().unwrap();
        let tasks = fixture.bound_tasks(names);
        let ordered: Vec<&BoundHarborTask> = tasks.values().collect();
        let plan = plan_document(config, &ordered).unwrap();
        let run = Self::from_plan_in(tempfile::tempdir().unwrap(), plan);
        std::fs::write(
            run.run_dir().join("dataset.lock.json"),
            fixture.lock.to_json_bytes().unwrap(),
        )
        .unwrap();
        (run, fixture)
    }

    /// A run directory under `root` carrying the plan and the unconditional
    /// stored config.
    fn from_plan_in(root: tempfile::TempDir, plan: EvalRunPlanDocument) -> Self {
        let run_dir = root.path();
        std::fs::create_dir(run_dir.join("records")).unwrap();
        std::fs::create_dir(run_dir.join("trials")).unwrap();
        std::fs::write(
            run_dir.join("plan.json"),
            serde_json::to_vec_pretty(&plan).unwrap(),
        )
        .unwrap();
        std::fs::write(
            run_dir.join("eval.yaml"),
            serde_yaml::to_string(&plan.config).unwrap().into_bytes(),
        )
        .unwrap();
        Self {
            root,
            plan,
            clock: Rc::new(SimClock::new()),
        }
    }

    fn run_dir(&self) -> PathBuf {
        self.root.path().to_path_buf()
    }

    fn journal(&self) -> EvalJournal {
        let path = self.run_dir().join("journal.jsonl");
        if path.exists() {
            return EvalJournal::reopen(&path, self.clock.clone()).unwrap().0;
        }
        EvalJournal::create(
            &path,
            self.clock.clone(),
            EvalJournalEvent::Opened {
                schema: JOURNAL_SCHEMA.to_owned(),
                generation: 0,
                plan_digest: self.plan.digest().unwrap(),
                comparability_key: self.plan.comparability_key.clone(),
                aiperf: "0.0.0".to_owned(),
            },
        )
        .unwrap()
    }

    fn admit(
        &self,
        task: &str,
        events: &dyn Fn(&TrialKey, &str) -> Vec<EvalJournalEvent>,
    ) -> TrialKey {
        let key = key(task);
        let trial_dir = self.run_dir().join(key.directory().as_str());
        let digest = write_trajectory(&trial_dir, &fixture_trajectory());
        write_trial_document(
            &trial_dir,
            &key,
            Some(&format!("fixture/{task}@sha256:{}", "b".repeat(64))),
        );
        let mut journal = self.journal();
        for event in events(&key, &digest) {
            journal.append(event).unwrap();
        }
        key
    }
}

fn finished(key: &TrialKey, digest: &str) -> EvalJournalEvent {
    EvalJournalEvent::TrialFinished {
        key: key.clone(),
        classification: TrialClassification::Scored {
            passed: true,
            authority: Authority::AiperfVerified,
        },
        reward: Some(1.0),
        record: crate::model::wire::trial::identity::RunRelativePath::new(format!(
            "{}/verify-0/verification.json",
            key.directory().as_str()
        ))
        .unwrap(),
        trajectory_sha256: Some(digest.to_owned()),
        stop: Some(AgentStopReason::Submitted),
        frozen_patch: false,
        session_retire_errors: 0,
    }
}

fn request(run_dir: &Path) -> BindEvalRunRequest {
    BindEvalRunRequest {
        run_dir: run_dir.to_path_buf(),
        trial_filter: None,
        image_override: None,
        repository_overrides: None,
    }
}

#[cfg(unix)]
#[test]
fn a_v2_sealed_trial_restores_only_its_acquired_ordinal_and_checks_receipts() {
    use crate::model::wire::dataset::{
        AcquiredDatasetMember, DatasetLockV2, DatasetProvenance, DatasetRelease,
        DatasetReleaseMember, DatasetTaskSource,
    };
    let fixture = Fixture::new(&["alpha", "beta"]);
    let release = DatasetRelease::new(
        "replay-fixture".into(),
        "1.0".into(),
        DatasetProvenance::Hub {
            service: "https://example.invalid".into(),
        },
        fixture
            .lock
            .metadata()
            .members()
            .iter()
            .map(|member| DatasetReleaseMember {
                ordinal: member.ordinal(),
                name: member.name().to_owned(),
                root_filter_name: None,
                source: DatasetTaskSource::Git {
                    url: member.git_url().to_owned(),
                    commit: if member.ordinal() == 0 {
                        "f".repeat(40)
                    } else {
                        member.git_commit_id().to_owned()
                    },
                    path: member.path().to_owned(),
                },
            })
            .collect(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let selection = release.select_ordinals(&[1], None).unwrap();
    let receipt = &fixture.lock.members()[1];
    let lock = DatasetLockV2::new(
        release,
        selection,
        vec![AcquiredDatasetMember {
            ordinal: 1,
            name: "beta".into(),
            harbor_sha256: receipt.harbor_sha256.clone(),
            source_digest: receipt.source_digest.clone(),
            normalized_package_digest: receipt.normalized_package_digest.clone(),
        }],
    )
    .unwrap();
    let task = BoundHarborTask::bind_v2(&fixture.imported[1], &lock, 1).unwrap();
    let plan = plan_document(fixture.config(&["beta"]), &[&task]).unwrap();
    let run = RunFixture::from_plan_in(tempfile::tempdir().unwrap(), plan);
    std::fs::write(
        run.run_dir().join("dataset.lock.json"),
        lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    let expected = run.admit("beta", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
            EvalJournalEvent::Closed { complete: true },
        ]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    assert_eq!(bound.trials.len(), 1);
    assert_eq!(bound.trials[0].key, expected);
    assert_eq!(bound.trials[0].environment.workdir, "/testbed");
    let mut corrupt = lock.acquired().to_vec();
    corrupt[0].harbor_sha256 = "c".repeat(64);
    let corrupt =
        DatasetLockV2::new(lock.release().clone(), lock.selection().clone(), corrupt).unwrap();
    let error = restore_hub_member(
        &corrupt,
        &BTreeMap::from([(TASK_URL.to_owned(), fixture.repository.clone())]),
        HarborDatasetSourceLimits {
            bytes: 1048576,
            entries: 100,
        },
        "beta",
        1,
    )
    .unwrap_err();
    assert!(error.contains("diverges from the dataset lock"), "{error}");
}

#[test]
fn a_sealed_finished_trial_binds_with_its_restored_environment() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
            EvalJournalEvent::Closed { complete: true },
        ]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    assert_eq!(bound.trials.len(), 1);
    let trial = &bound.trials[0];
    assert_eq!(trial.key, key);
    assert!(!trial.verify_incomplete);
    assert_eq!(trial.recorded_image, trial.executed_image);
    assert_eq!(trial.environment.workdir, "/testbed");
    assert_eq!(
        trial
            .environment
            .cpus
            .and_then(aiperf_core::host_probe::cpu::CpuLimit::whole_cpus),
        Some(1)
    );
    assert_eq!(trial.environment.memory_mb, Some(512));
    assert_eq!(
        trial.environment.network,
        crate::model::wire::policy::PhaseNetwork::NoNetwork
    );
    assert!(trial.environment.workspace_source.is_none());
    // The restored interpreter is the live execution recipe (`/bin/sh -lc`),
    // not a different shell.
    assert_eq!(trial.environment.interpreter, vec!["/bin/sh", "-lc"]);
    // The stored config declares no command deadline: the restored value is
    // the agent presets' declared default, what the live run resolved.
    assert_eq!(
        trial.environment.command_timeout_ns,
        PRESET_DEFAULT_COMMAND_TIMEOUT_NS
    );
}

#[test]
fn replay_restores_an_unnamed_root_task_with_its_source_name_context() {
    let fixture = Fixture::with_labels(&["."], &["root-display"]);
    let source_name = fixture.lock.metadata().members()[0].default_task_name();
    assert_eq!(fixture.imported[0].package.id(), source_name);
    assert_ne!(source_name, "root-display");
    let config = fixture.config(&["root-display"]);
    config.validate().unwrap();
    let tasks = fixture.bound_tasks(&["root-display"]);
    let ordered = tasks.values().collect::<Vec<_>>();
    let plan = plan_document(config, &ordered).unwrap();
    let run = RunFixture::from_plan_in(tempfile::tempdir().unwrap(), plan);
    std::fs::write(
        run.run_dir().join("dataset.lock.json"),
        fixture.lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    let key = run.admit("root-display", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
            EvalJournalEvent::Closed { complete: true },
        ]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    assert_eq!(bound.trials.len(), 1);
    assert_eq!(bound.trials[0].key, key);
    assert_eq!(bound.trials[0].environment.workdir, "/testbed");
}

#[test]
fn a_stored_command_deadline_is_the_restored_deadline() {
    let (run, _fixture) = RunFixture::with_config(&["alpha"], |config| {
        config.agent.limits.command_timeout_seconds = Some(600.0);
    });
    let key = run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
            EvalJournalEvent::Closed { complete: true },
        ]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    let trial = &bound.trials[0];
    assert_eq!(trial.key, key);
    // A run recorded with a 600 s command budget replays at 600 s, never at
    // a silently defaulted deadline.
    assert_eq!(trial.environment.command_timeout_ns, 600_000_000_000);
}

#[test]
fn an_agent_complete_verify_incomplete_trial_replays_labelled() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
        ]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert_eq!(bound.trials.len(), 1);
    assert!(bound.trials[0].verify_incomplete);
}

#[test]
fn an_unsealed_trial_is_excluded_with_a_typed_reason() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = run.admit("alpha", &|key, _digest| {
        vec![EvalJournalEvent::TrialStarted {
            key: key.clone(),
            verify_only: false,
        }]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.trials.is_empty());
    assert_eq!(
        bound.exclusions,
        vec![EvalReplayExclusion {
            key,
            reason: EvalReplayExclusionReason::Unsealed,
        }]
    );
}

#[test]
fn a_trial_without_image_identity_is_excluded_with_a_typed_reason() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
        ]
    });
    // The persisted trial record lost its image identity: replay cannot
    // name the recorded image, so the trial is excluded with the typed
    // reason rather than silently restored onto an unnamed image.
    write_trial_document(&run.run_dir().join(key.directory().as_str()), &key, None);
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.trials.is_empty());
    assert_eq!(
        bound.exclusions,
        vec![EvalReplayExclusion {
            key,
            reason: EvalReplayExclusionReason::MissingImageIdentity,
        }]
    );
}

#[test]
fn a_run_directory_without_eval_yaml_refuses_before_trial_reads() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    std::fs::remove_file(run.run_dir().join("eval.yaml")).unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert!(matches!(error, EvalReplayBindError::Config(_)), "{error:?}");
}

#[test]
fn a_config_diverging_from_the_plan_refuses() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let mut edited: serde_json::Value =
        serde_yaml::from_slice(&std::fs::read(run.run_dir().join("eval.yaml")).unwrap()).unwrap();
    edited["run"]["seed"] = serde_json::json!(99);
    std::fs::write(
        run.run_dir().join("eval.yaml"),
        serde_yaml::to_string(&edited).unwrap().into_bytes(),
    )
    .unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert_eq!(error, EvalReplayBindError::ConfigMismatch);
}

#[test]
fn a_lock_over_64_mib_rebinds_without_changing_its_canonical_identity() {
    let (run, fixture) = RunFixture::new(&["alpha"]);
    run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
            EvalJournalEvent::Closed { complete: true },
        ]
    });
    let names = vec!["alpha".to_owned()];
    let expected_lock = fixture.lock.digest_sha256().to_owned();
    let expected_selection = fixture
        .lock
        .select(&names, None)
        .unwrap()
        .digest_sha256()
        .to_owned();
    assert_eq!(expected_lock, run.plan.lock_sha256);
    assert_eq!(expected_selection, run.plan.selection_sha256);

    let path = run.run_dir().join("dataset.lock.json");
    let before = bind_eval_run(&request(&run.run_dir())).unwrap();
    let mut raw = vec![b' '; 64 * 1024 * 1024 + 1];
    raw.extend_from_slice(&std::fs::read(&path).unwrap());
    assert!(raw.len() > 64 * 1024 * 1024);
    std::fs::write(&path, &raw).unwrap();

    let large_lock = HarborDatasetLockV1::from_json_bytes(&raw).unwrap();
    assert_eq!(large_lock.digest_sha256(), expected_lock);
    assert_eq!(
        large_lock.select(&names, None).unwrap().digest_sha256(),
        expected_selection
    );
    let after = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert_eq!(before.trials.len(), 1);
    assert_eq!(after.trials.len(), 1);
    assert_eq!(after.trials[0].key, before.trials[0].key);
    assert_eq!(
        after.trials[0].executed_image,
        before.trials[0].executed_image
    );
    assert_eq!(after.exclusions, before.exclusions);
    assert_eq!(std::fs::read(path).unwrap(), raw);
}

#[test]
fn a_tampered_lock_refuses() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let bytes = std::fs::read(run.run_dir().join("dataset.lock.json")).unwrap();
    let mut lock: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    lock["members"][0]["harbor_sha256"] = serde_json::json!("0".repeat(64));
    std::fs::write(
        run.run_dir().join("dataset.lock.json"),
        serde_json::to_vec(&lock).unwrap(),
    )
    .unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert!(
        matches!(error, EvalReplayBindError::LockMismatch(_)),
        "{error:?}"
    );
}

#[test]
fn a_seal_digest_mismatch_excludes_the_trial() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = run.admit("alpha", &|key, _digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: "c".repeat(64),
            },
        ]
    });
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.trials.is_empty());
    assert_eq!(
        bound.exclusions,
        vec![EvalReplayExclusion {
            key,
            reason: EvalReplayExclusionReason::TrajectoryRefused("seal_digest_mismatch"),
        }]
    );
}

#[test]
fn a_journal_opened_plan_digest_mismatch_refuses() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
        ]
    });
    // Rewrite the journal's opened record with a foreign plan digest: the
    // membership is otherwise valid, so only the cross-file check catches it.
    let journal_path = run.run_dir().join("journal.jsonl");
    let content = std::fs::read_to_string(&journal_path).unwrap();
    let foreign = format!("\"plan_digest\":\"{}\"", "0".repeat(64));
    let rewritten = content
        .replace(
            &format!("\"plan_digest\":\"{}\"", run.plan.digest().unwrap()),
            &foreign,
        )
        .to_owned();
    assert_ne!(content, rewritten, "the fixture digest must be replaced");
    std::fs::write(&journal_path, rewritten).unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert!(
        matches!(error, EvalReplayBindError::Journal(_)),
        "{error:?}"
    );
}

#[test]
fn a_redacted_trajectory_is_refused() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = key("alpha");
    let trial_dir = run.run_dir().join(key.directory().as_str());
    let mut records = fixture_trajectory();
    records[0].persistence =
        Some(aiperf_core::model::agent::trajectory::PersistenceProvenance::EnvSourcedRedacted);
    let digest = write_trajectory(&trial_dir, &records);
    write_trial_document(
        &trial_dir,
        &key,
        Some(&format!("fixture/alpha@sha256:{}", "b".repeat(64))),
    );
    let mut journal = run.journal();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: key.clone(),
            verify_only: false,
        })
        .unwrap();
    journal
        .append(EvalJournalEvent::AgentStageSealed {
            key: key.clone(),
            trajectory_sha256: digest,
        })
        .unwrap();
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.trials.is_empty());
    assert_eq!(
        bound.exclusions,
        vec![EvalReplayExclusion {
            key,
            reason: EvalReplayExclusionReason::TrajectoryRefused("env_sourced_redacted"),
        }]
    );
}

#[test]
fn a_trial_filter_selects_and_unknown_filters_refuse() {
    let (run, _fixture) = RunFixture::new(&["alpha", "beta"]);
    let events: Vec<EvalJournalEvent> = Vec::new();
    let _ = events;
    for task in ["alpha", "beta"] {
        run.admit(task, &|key, digest| {
            vec![
                EvalJournalEvent::TrialStarted {
                    key: key.clone(),
                    verify_only: false,
                },
                EvalJournalEvent::AgentStageSealed {
                    key: key.clone(),
                    trajectory_sha256: digest.to_owned(),
                },
                finished(key, digest),
            ]
        });
    }
    let alpha = key("alpha").to_string();
    let mut filter = BTreeSet::new();
    filter.insert(alpha.clone());
    let bound = bind_eval_run(&BindEvalRunRequest {
        run_dir: run.run_dir(),
        trial_filter: Some(filter),
        image_override: None,
        repository_overrides: None,
    })
    .unwrap();
    assert_eq!(bound.trials.len(), 1);
    assert_eq!(bound.trials[0].key.to_string(), alpha);
    let mut bogus = BTreeSet::new();
    bogus.insert("p/nope/rep-0/trial-0".to_owned());
    let error = bind_eval_run(&BindEvalRunRequest {
        run_dir: run.run_dir(),
        trial_filter: Some(bogus),
        image_override: None,
        repository_overrides: None,
    })
    .unwrap_err();
    assert!(matches!(error, EvalReplayBindError::InvalidTrialFilter(_)));
}

#[test]
fn a_redacted_elided_blob_is_refused() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = key("alpha");
    let trial_dir = run.run_dir().join(key.directory().as_str());
    let mut records = fixture_trajectory();
    let TrajectoryEvent::ModelCallPlanned(planned) = &mut records[0].event else {
        panic!("fixture record 0 is a planned model call");
    };
    planned.sampling = Blob::elided(17);
    let digest = write_trajectory(&trial_dir, &records);
    write_trial_document(
        &trial_dir,
        &key,
        Some(&format!("fixture/alpha@sha256:{}", "b".repeat(64))),
    );
    let mut journal = run.journal();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: key.clone(),
            verify_only: false,
        })
        .unwrap();
    journal
        .append(EvalJournalEvent::AgentStageSealed {
            key: key.clone(),
            trajectory_sha256: digest,
        })
        .unwrap();
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.trials.is_empty());
    assert_eq!(
        bound.exclusions,
        vec![EvalReplayExclusion {
            key,
            reason: EvalReplayExclusionReason::TrajectoryRefused("elided_blob"),
        }]
    );
}

#[test]
fn a_record_after_the_terminal_stop_is_refused() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    let key = key("alpha");
    let trial_dir = run.run_dir().join(key.directory().as_str());
    let mut records = fixture_trajectory();
    records.push(record(
        5,
        6_000,
        TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
            call: ModelCallIndex::new(1),
            appended: vec![blob(5, br#"{"role":"user","content":"again"}"#)],
            policy_records: Vec::new(),
            tools: None,
            sampling: blob(6, br#"{"temperature":0.0}"#),
            max_output_tokens: Some(16),
        }),
    ));
    let digest = write_trajectory(&trial_dir, &records);
    write_trial_document(
        &trial_dir,
        &key,
        Some(&format!("fixture/alpha@sha256:{}", "b".repeat(64))),
    );
    let mut journal = run.journal();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: key.clone(),
            verify_only: false,
        })
        .unwrap();
    journal
        .append(EvalJournalEvent::AgentStageSealed {
            key: key.clone(),
            trajectory_sha256: digest,
        })
        .unwrap();
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.trials.is_empty());
    assert_eq!(
        bound.exclusions,
        vec![EvalReplayExclusion {
            key,
            reason: EvalReplayExclusionReason::TrajectoryRefused("trailing_record_after_stop"),
        }]
    );
}

#[test]
fn a_journal_trial_outside_the_plan_refuses_as_membership_mismatch() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    // The journal names a trial the plan never planned: the run directory is
    // mixed or corrupt, so binding refuses before any trial read instead of
    // sorting the foreign key last.
    let ghost = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "ghost".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    let mut journal = run.journal();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: ghost,
            verify_only: false,
        })
        .unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert_eq!(error, EvalReplayBindError::MembershipMismatch);
}

#[test]
fn an_unknown_trial_filter_refuses_before_membership_ordering() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    // Both defects present: an unknown --trial identity and a journaled
    // trial the plan never named. The filter is validated first — before
    // candidate ordering, restoration acquisition, and trajectory reads.
    let ghost = TrialKey {
        repetition: RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "ghost".to_owned(),
            repetition_index: 0,
        },
        trial_index: 0,
    };
    let mut journal = run.journal();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: ghost,
            verify_only: false,
        })
        .unwrap();
    let mut filter = BTreeSet::new();
    filter.insert("p/nope/rep-0/trial-0".to_owned());
    let error = bind_eval_run(&BindEvalRunRequest {
        run_dir: run.run_dir(),
        trial_filter: Some(filter),
        image_override: None,
        repository_overrides: None,
    })
    .unwrap_err();
    assert!(matches!(error, EvalReplayBindError::InvalidTrialFilter(_)));
}

#[test]
fn repository_overrides_merge_with_the_stored_mappings() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
        ]
    });
    // An override that names no stored repository must not drop the stored
    // mapping: overrides resolve ahead of stored mappings per locked URL,
    // they do not replace the map wholesale.
    let overrides = BTreeMap::from([(
        "https://example.invalid/unused.git".to_owned(),
        PathBuf::from("/nonexistent-unused-repository"),
    )]);
    let bound = bind_eval_run(&BindEvalRunRequest {
        run_dir: run.run_dir(),
        trial_filter: None,
        image_override: None,
        repository_overrides: Some(overrides),
    })
    .unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    assert_eq!(bound.trials.len(), 1);
}

#[test]
fn an_image_override_retargets_the_executed_identity() {
    let (run, _fixture) = RunFixture::new(&["alpha"]);
    run.admit("alpha", &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            finished(key, digest),
        ]
    });
    let bound = bind_eval_run(&BindEvalRunRequest {
        run_dir: run.run_dir(),
        trial_filter: None,
        image_override: Some(format!("retarget/alpha@sha256:{}", "d".repeat(64))),
        repository_overrides: None,
    })
    .unwrap();
    assert_eq!(bound.trials.len(), 1);
    let trial = &bound.trials[0];
    assert!(trial.recorded_image.starts_with("fixture/alpha@"));
    assert!(trial.executed_image.starts_with("retarget/alpha@"));
}

/// Copies the shared Open Lab overlay fixture under `root`, with the
/// cache-isolation policy neutralized: the binder refuses an overlay that
/// immutably demands a cache transform, because the replay declares its own
/// policy at replay time. The overlay lives under the run root so it stays
/// alive for the fixture's lifetime.
fn openlab_overlay(root: &Path) -> PathBuf {
    fn copy(source: &Path, dest: &Path) {
        std::fs::create_dir_all(dest).unwrap();
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let path = dest.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy(&entry.path(), &path);
            } else {
                std::fs::copy(entry.path(), path).unwrap();
            }
        }
    }
    let overlay = root.join("overlay");
    copy(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../aiperf/fixtures/openlab_overlay"),
        &overlay,
    );
    let descriptor = std::fs::read_to_string(overlay.join("overlay.toml")).unwrap();
    let descriptor = descriptor
        .replace(
            "cache_isolation = \"fixed_shape_first_message\"",
            "cache_isolation = \"disabled\"",
        )
        .replace(
            "first_message_prefix_digits = 32",
            "first_message_prefix_digits = 0",
        );
    std::fs::write(overlay.join("overlay.toml"), descriptor).unwrap();
    overlay
}

/// A run directory over a bound Open Lab overlay: the retained overlay is
/// the run's lock material, so the plan's identities come from the real
/// `crate::execution::task::openlab::bind`.
fn openlab_run(task: &str, command_timeout_seconds: Option<f64>) -> RunFixture {
    let root = tempfile::tempdir().unwrap();
    let overlay = openlab_overlay(root.path());
    let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": { "kind": "openlab", "overlay": overlay, "tasks": [task] },
        "endpoint_profiles": {
            "p": { "urls": ["http://127.0.0.1:9/v1"], "model": "m", "streaming": true }
        },
        "agent": {
            "kind": "native", "preset": "aiperf-shell-v1",
            "limits": { "model_calls": 8, "wall_time_seconds": 600.0 },
            "sampling": { "temperature": 0.0, "max_output_tokens": 64 }
        },
        "sandbox": {},
        "run": { "seed": 7, "concurrency": { "trials": 1 }, "retry": { "max_trials": 1 } },
    }))
    .unwrap();
    config.agent.limits.command_timeout_seconds = command_timeout_seconds;
    config.validate().unwrap();
    let bound = crate::execution::task::openlab::bind(&config, Path::new("/")).unwrap();
    let ordered: Vec<&BoundHarborTask> = bound.tasks.iter().collect();
    let plan = plan_document(config, &ordered).unwrap();
    RunFixture::from_plan_in(root, plan)
}

fn admit_openlab_trial(run: &RunFixture, task: &str) -> TrialKey {
    run.admit(task, &|key, digest| {
        vec![
            EvalJournalEvent::TrialStarted {
                key: key.clone(),
                verify_only: false,
            },
            EvalJournalEvent::AgentStageSealed {
                key: key.clone(),
                trajectory_sha256: digest.to_owned(),
            },
            finished(key, digest),
            EvalJournalEvent::Closed { complete: true },
        ]
    })
}

#[test]
fn an_openlab_run_binds_against_the_retained_overlay_identities() {
    let run = openlab_run("live-agent", None);
    let key = admit_openlab_trial(&run, "live-agent");
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    assert_eq!(bound.trials.len(), 1);
    let trial = &bound.trials[0];
    assert_eq!(trial.key, key);
    // The recorded trial ran image-native: the live Open Lab binding
    // stages no workspace tree, so restoration stages none.
    assert!(trial.environment.workspace_source.is_none());
    // The overlay's immutable ceiling (the fixture's 10 s capability cap)
    // narrows the preset default, exactly as the live control application
    // narrows the resolved spec limit.
    assert_eq!(trial.environment.command_timeout_ns, 10_000_000_000);
}

#[test]
fn an_openlab_run_honors_a_stored_command_deadline_below_the_ceiling() {
    let run = openlab_run("live-agent", Some(5.0));
    admit_openlab_trial(&run, "live-agent");
    let bound = bind_eval_run(&request(&run.run_dir())).unwrap();
    assert!(bound.exclusions.is_empty(), "{:?}", bound.exclusions);
    // The stored config's 5 s deadline narrows below the overlay's 10 s
    // ceiling; the ceiling alone never sets the replayed deadline.
    assert_eq!(
        bound.trials[0].environment.command_timeout_ns,
        5_000_000_000
    );
}

#[test]
fn an_openlab_run_refuses_a_mutated_retained_overlay() {
    let run = openlab_run("live-agent", None);
    std::fs::write(
        run.run_dir()
            .join("overlay/tasks/live-agent/instruction.md"),
        "mutated after publication\n",
    )
    .unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert!(
        matches!(error, EvalReplayBindError::LockMismatch(_)),
        "a mutated overlay must fail the plan's lock identity: {error:?}"
    );
}

#[test]
fn an_openlab_run_refuses_an_unbound_selection_digest() {
    let mut run = openlab_run("live-agent", None);
    run.plan.selection_sha256 = "1".repeat(64);
    std::fs::write(
        run.run_dir().join("plan.json"),
        serde_json::to_vec_pretty(&run.plan).unwrap(),
    )
    .unwrap();
    let error = bind_eval_run(&request(&run.run_dir())).unwrap_err();
    assert!(
        matches!(error, EvalReplayBindError::LockMismatch(_)),
        "a selection digest the overlay does not reproduce must refuse: {error:?}"
    );
}

#[test]
fn duplicate_names_restore_each_ordinal_including_identical_repeated_sources() {
    let fixture =
        Fixture::with_labels(&["alpha", "beta", "alpha"], &["shared", "shared", "shared"]);
    let config = fixture.config(&["shared"]);
    let tasks = fixture.bound_tasks(&["shared"]);
    assert_eq!(tasks.len(), 3);
    let plan = plan_document(config.clone(), &tasks.values().collect::<Vec<_>>()).unwrap();
    assert_ne!(plan.tasks[0].source_digest, plan.tasks[1].source_digest);
    assert_eq!(plan.tasks[0].source_digest, plan.tasks[2].source_digest);
    let executable_lock = ExecutableDatasetLock::V1(fixture.lock.clone());
    let mut restoration =
        Restoration::acquire(&plan, &config, Some(&executable_lock), None).unwrap();
    for ordinal in [2, 1, 0, 1] {
        let trial = RepetitionKey {
            endpoint_profile_id: "p".into(),
            task_id: format!("shared.{ordinal:08}"),
            repetition_index: 0,
        };
        restoration.environment_for(&trial).unwrap();
    }
    let Restoration::Harbor(harbor) = restoration else {
        panic!("Harbor fixture")
    };
    assert_eq!(
        harbor.restored.keys().copied().collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn a_partial_duplicate_selection_keeps_its_published_digest_and_replay_source() {
    let fixture =
        Fixture::with_labels(&["alpha", "beta", "alpha"], &["shared", "shared", "shared"]);
    let mut config = fixture.config(&["shared"]);
    let DatasetConfig::Harbor {
        selected_ordinals, ..
    } = &mut config.dataset
    else {
        panic!("Harbor fixture")
    };
    *selected_ordinals = Some(vec![1]);
    let selection = fixture
        .lock
        .select_ordinals(&["shared".into()], &[1], None)
        .unwrap();
    let task = BoundHarborTask::bind(&fixture.imported[1], &fixture.lock, &selection, 1).unwrap();
    let plan = plan_document(config.clone(), &[&task]).unwrap();
    let run = RunFixture::from_plan_in(tempfile::tempdir().unwrap(), plan);
    std::fs::write(
        run.run_dir().join("dataset.lock.json"),
        fixture.lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    let lock = validate_lock(&run.run_dir(), &run.plan).unwrap().unwrap();
    let stored = read_stored_config(&run.run_dir()).unwrap();
    validate_config_against_plan(&run.plan, &stored).unwrap();
    let mut restoration = Restoration::acquire(&run.plan, &stored, Some(&lock), None).unwrap();
    let trial = RepetitionKey {
        endpoint_profile_id: "p".into(),
        task_id: "shared".into(),
        repetition_index: 0,
    };
    restoration.environment_for(&trial).unwrap();
    let Restoration::Harbor(harbor) = &restoration else {
        panic!("Harbor fixture")
    };
    assert_eq!(harbor.restored.keys().copied().collect::<Vec<_>>(), [1]);
    assert_eq!(harbor.selection.digest_sha256(), selection.digest_sha256());
    let mut invalid = run.plan.clone();
    let DatasetConfig::Harbor {
        selected_ordinals, ..
    } = &mut invalid.config.dataset
    else {
        panic!("Harbor fixture")
    };
    *selected_ordinals = Some(vec![0]);
    assert!(validate_lock(&run.run_dir(), &invalid).is_err());
}
