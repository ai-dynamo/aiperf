// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Genuine suite journal/parent cancellation controls over the original framed fake provider.
//! These are not model/provider/parity execution proof.

use super::*;
use crate::source::import::NativeSourceAcquirer;

use crate::execution::task::harbor::OriginalHarborTask;
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::model::wire::step::result::{ProgramAggregate, StepVerificationWitness};
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::record::VerifyRecord;

pub(super) fn program_source(root: &tempfile::TempDir) -> std::path::PathBuf {
    let source = root.path().join("task");
    for directory in ["environment", "tests", "steps/one", "steps/two"] {
        std::fs::create_dir_all(source.join(directory)).unwrap();
    }
    let verifier = "[verifier]\nenvironment_mode = 'separate'\n[verifier.environment]\ndocker_image = 'grader:fixture'\nworkdir = '/work'\nnetwork_mode = 'no-network'\n";
    let manifest = format!(
        "schema_version = '1.0'\nmulti_step_reward_strategy = 'mean'\nartifacts = ['/work/answer.txt']\n[environment]\nworkdir = '/work'\nnetwork_mode = 'no-network'\n{verifier}\n[[steps]]\nname = 'one'\n[[steps]]\nname = 'two'\n"
    );
    std::fs::write(source.join("task.toml"), manifest).unwrap();
    for (path, contents) in [
        ("environment/Dockerfile", "FROM fixture\n"),
        (
            "environment/fake-image.json",
            r#"{"task":"networks","workdir":"/work","files":{}}"#,
        ),
        ("tests/test.sh", "exit 0\n"),
        ("tests/fake-expect.json", r#"{"answer.txt":"42"}"#),
        (
            "tests/fake-image.json",
            r#"{"task":"grader","workdir":"/work","files":{"/tests/test.sh":"bundled verifier","/tests/fake-expect.json":"{\"/work/answer.txt\":\"42\"}"}}"#,
        ),
        ("steps/one/instruction.md", "first"),
        ("steps/two/instruction.md", "second"),
    ] {
        std::fs::write(source.join(path), contents).unwrap();
    }
    source
}

fn fixture_git(root: &Path, args: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("LC_ALL", "C")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_AUTHOR_DATE", "2000-01-01T00:00:00Z")
        .env("GIT_COMMITTER_DATE", "2000-01-01T00:00:00Z")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "fixture Git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn acquired_program_fixture(
    source: &Path,
    config: &mut EvalRunConfig,
) -> (crate::source::import::ImportedTask, TaskSourceIdentity) {
    const URL: &str = "https://example.invalid/suite-program/tasks.git";
    let repository = source.parent().unwrap();
    let task_path = source.file_name().unwrap().to_str().unwrap();
    fixture_git(repository, &["init", "--quiet", "--object-format=sha1"]);
    fixture_git(repository, &["add", "--", task_path]);
    fixture_git(
        repository,
        &[
            "-c",
            "user.name=Suite Program Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "original program source",
        ],
    );
    let revision = fixture_git(repository, &["rev-parse", "HEAD"]);
    let registry = serde_json::to_vec(&serde_json::json!([{
        "name": "suite-program-fixture", "version": "1.0", "description": "program fixture",
        "tasks": [{ "name": "networks", "git_url": URL, "git_commit_id": revision, "path": task_path }]
    }]))
    .unwrap();
    let metadata = crate::source::import::resolve_metadata_lock(
        &registry,
        "https://example.invalid/suite-program/registry.git",
        &"a".repeat(40),
        "suite-program-fixture",
        "1.0",
    )
    .unwrap();
    let (lock, mut imported) = crate::source::import::acquire_dataset_lock(
        metadata,
        &std::collections::HashMap::from([(
            URL.to_owned(),
            repository.to_str().unwrap().to_owned(),
        )]),
        &NativeSourceAcquirer,
        crate::model::wire::import::HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        },
    )
    .unwrap();
    assert_eq!(imported.len(), 1);
    let selection = lock.select(&["networks".to_owned()], None).unwrap();
    let member = TaskSourceIdentity::from_v1(&lock, &selection, 0).unwrap();
    let lock_path = repository.join("program-dataset.lock.json");
    aiperf_core::fsio::artifact_file::write_create_new(&lock_path, &lock.to_json_bytes().unwrap())
        .unwrap();
    let crate::runs::scheduler::run_config::DatasetConfig::Harbor {
        lock: configured_lock,
        repositories,
        tasks,
        ..
    } = &mut config.dataset
    else {
        panic!("program scheduling fixture must retain its Harbor dataset configuration");
    };
    assert_eq!(tasks.len(), 1);
    assert_eq!(tasks[0], "networks");
    *configured_lock = lock_path;
    *repositories = BTreeMap::from([(URL.to_owned(), repository.to_path_buf())]);
    config.validate().unwrap();
    (imported.pop().unwrap(), member)
}

pub(super) async fn prepared_program_tasks(
    source: &Path,
    config: &mut EvalRunConfig,
    state: &Arc<FakeContainerState>,
    images: &[(&Path, &str)],
) -> BTreeMap<String, BoundHarborTask> {
    let (imported, member) = acquired_program_fixture(source, config);
    let count = imported.package.execution_plan().steps().len();
    let environments: Vec<_> = (0..count)
        .map(|ordinal| {
            crate::execution::task::environment::prepare_task_environment(
                &imported,
                ordinal,
                config,
                |_| None,
            )
            .unwrap()
        })
        .collect();
    let original = OriginalHarborTask::materialize(imported).unwrap();
    let mut bindings: Vec<_> = environments
        .into_iter()
        .enumerate()
        .map(|(ordinal, environment)| {
            let mut binding = original.bind_step(member.clone(), ordinal, None).unwrap();
            binding.install_task_environment(environment).unwrap();
            binding
        })
        .collect();
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        crate::runs::scheduler::frozen_clock::FrozenClock::new();
    let preparer = crate::runs::trial::HarborWorker::open_on(
        &crate::runs::trial::LocalProvider::Fake(state.clone()),
        &clock,
        None,
    )
    .unwrap();
    let preparation = preparer.services(&clock);
    let runtime = preparation.image_runtime.as_deref().unwrap();
    for (image_root, image) in images {
        crate::execution::task_image::build_bound_task_image(
            runtime,
            image_root,
            image,
            "none",
            &bindings[0].manifest.source_digest,
            None,
        )
        .unwrap();
    }
    for binding in &mut bindings {
        crate::execution::task::image::workdir::resolve(binding, Some(runtime)).unwrap();
    }
    preparer.close().await;
    let task = BoundHarborTask::from_prepared_bindings(bindings).unwrap();
    assert!(task.prepared_program().is_some());
    BTreeMap::from([("networks".to_owned(), task)])
}

#[tokio::test(flavor = "current_thread")]
async fn actual_final_publication_cancel_has_no_parent_or_finished_but_disabled_keeps_mean() {
    tokio::task::LocalSet::new()
        .run_until(Box::pin(async {
            for cancelled in [false, true] {
                let root = tempfile::tempdir().unwrap();
                let source = program_source(&root);
                let mut wire = serde_json::to_value(config(
                    &["networks"],
                    &["p"],
                    serde_json::json!({"concurrency":{"trials":1}}),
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
                    &[(&source.join("tests"), "grader:fixture")],
                ).await;
                let plan = plan_document(config, &tasks.values().collect::<Vec<_>>()).unwrap();
                let key = TrialKey {
                    repetition: RepetitionKey { endpoint_profile_id: "p".to_owned(),
                    task_id: "networks".to_owned(),
                    repetition_index: 0, },
                    trial_index: 0,
                };
                let mut hooks = EvalRunHooks::default();
                if cancelled {
                    hooks.cancel_final_program_publication = Some(key.clone());
                } else {
                    hooks.disable_final_program_verification = Some(key.clone());
                }
                let directory = root.path().join("run");
                let result = run_eval_run(
                    &directory,
                    plan,
                    tasks,
                    services(
                        &state,
                        &sessions(&[("networks", "write /work/answer.txt 42")]),
                        hooks,
                        policy(),
                    ),
                )
                .await;
                let journal = read_journal(&directory.join("journal.jsonl")).unwrap();
                let trial = directory.join(key.directory().as_str());
                let first: StepVerificationWitness = serde_json::from_slice(
                    &std::fs::read(trial.join("verify-0/verification.json")).unwrap(),
                )
                .unwrap();
                assert!(
                    matches!(&first.verification, VerifyRecord::Verified { metrics, .. } if metrics.get("reward") == Some(&1.0))
                );
                let final_step: Value =
                    serde_json::from_slice(&std::fs::read(trial.join("step-1/settlement.json")).unwrap())
                        .unwrap();
                let final_verification: VerifyRecord =
                    serde_json::from_value(final_step["verification"].clone()).unwrap();
                assert_eq!(final_verification, VerifyRecord::NotRun {});
                assert_eq!(
                    journal
                        .iter()
                        .filter(|row| matches!(&row.event, EvalJournalEvent::StepClosed { .. }))
                        .count(),
                    2
                );
                let finished: Vec<_> = journal
                    .iter()
                    .filter(|row| matches!(&row.event, EvalJournalEvent::TrialFinished { .. }))
                    .collect();
                let parent_path = trial.join("verify-2/verification.json");
                if cancelled {
                    assert!(
                        result.is_err(),
                        "cancelled worker must not qualify a trial"
                    );
                    assert!(finished.is_empty());
                    assert!(!parent_path.exists());
                    let actual_closed: VerifyRecord = serde_json::from_slice(
                        &std::fs::read(trial.join("step-1/test-final-agent-closed.json")).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(actual_closed, final_verification);
                } else {
                    result.unwrap();
                    assert_eq!(finished.len(), 1);
                    assert!(
                        matches!(&finished[0].event, EvalJournalEvent::TrialFinished { reward: Some(reward), .. } if *reward == 1.0)
                    );
                    let parent: Value =
                        serde_json::from_slice(&std::fs::read(parent_path).unwrap()).unwrap();
                    assert_eq!(
                        serde_json::from_value::<VerifyRecord>(parent["verification"].clone()).unwrap(),
                        final_verification
                    );
                    let aggregate: ProgramAggregate =
                        serde_json::from_value(parent["program"].clone()).unwrap();
                    assert!(aggregate.settled);
                    assert_eq!(aggregate.reward.unwrap().metrics.get("reward"), Some(&1.0));
                }
                assert_eq!(state.live_containers(), 0);
            }
        }))
        .await;
}
