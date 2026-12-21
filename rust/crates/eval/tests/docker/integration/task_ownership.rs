// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual pre-intent binding and failed-original-close recovery through CLI pipes.

use crate::docker_integration::mechanism_fixture::spec;
use crate::execution::Deadline;
use crate::execution::contracts::execution::AUTHORITY_SOURCE_DIRECTORY;
use crate::execution::{
    task_custody::recording::{TaskResourceCustodyRecorder, TaskResourceCustodyRecovery},
    task_runtime::{EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest, TaskMechanism},
};
use crate::model::wire::task::runtime::{TaskRole, TaskRuntimeError, TrialExecutionContext};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::timeout;
use aiperf_core::fsio::artifact_file;
use aiperf_eval::docker::task_fixture::{read_call, write_fixture_cli, write_record_template};
use aiperf_eval::docker::{
    command_authority_available,
    task_mechanism::{
        DockerTaskMechanism,
        ownership::probe::{binding_name, parse_binding, read_private},
        probe::ConnectionSelectionProbe,
    },
};
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
};
use std::fs::File;
use std::{path::PathBuf, rc::Rc, time::Duration};

struct Interrupted {
    _root: tempfile::TempDir,
    fixture: PathBuf,
    directory: File,
    execution: TrialExecutionContext,
    clock: Rc<SimClock>,
    selection: ConnectionSelectionProbe,
    cli: String,
}

async fn interrupted(values: &[(&str, &str)]) -> Option<Interrupted> {
    if !command_authority_available() {
        return None;
    }
    let root = tempfile::tempdir().unwrap();
    let fixture = root.path().join("fixture");
    std::fs::create_dir(&fixture).unwrap();
    let cli = write_fixture_cli(&fixture).to_string_lossy().into_owned();
    let clock = Rc::new(SimClock::new());
    let dynamic_clock: Rc<dyn Clock> = clock.clone();
    let mut mechanism =
        DockerTaskMechanism::with_cli_for_test(&cli, dynamic_clock.clone()).unwrap();
    let selection = mechanism.selection_for_probe().with_values(values);
    mechanism.replace_selection_for_probe(selection.clone());
    for (variable, file) in [
        ("DOCKER_HOST", "host"),
        ("DOCKER_CONFIG", "config"),
        ("DOCKER_CERT_PATH", "cert-path"),
        ("DOCKER_TLS_VERIFY", "tls-verify"),
        ("SSH_AUTH_SOCK", "ssh-sock"),
    ] {
        let value = values
            .iter()
            .find_map(|(key, value)| (*key == variable).then_some(*value))
            .unwrap_or("");
        std::fs::write(fixture.join(format!("expect-{file}")), value).unwrap();
    }
    let context = values
        .iter()
        .find_map(|(key, value)| (*key == "DOCKER_CONTEXT").then_some(*value))
        .unwrap_or(if values.is_empty() {
            "fixture-original-context"
        } else {
            ""
        });
    std::fs::write(fixture.join("expect-context"), context).unwrap();
    let parent = File::open(root.path()).unwrap();
    let directory = artifact_file::create_private_directory_at(&parent, "role").unwrap();
    let execution = TrialExecutionContext {
        profile: "model".into(),
        task: "original-task".into(),
        repetition_index: 0,
        trial: 0,
        generation: 1,
    };
    let recorder =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .unwrap();
    let factory = EvalTaskFactory::new(Rc::new(mechanism)).with_resource_custody(recorder.clone());
    let mut spec = spec("sha256:proof");
    // The echo fixture cannot resolve this explicit lookup: its real echoed
    // Resolve frame is a protocol error, not a fabricated runtime outcome.
    spec.user = Some("0:0".into());
    let label = EnvLabel::new("runlab1").unwrap();
    let prepared = factory
        .admit(TaskAdmissionRequest {
            topology: None,
            source_install: None,
            spec: &spec,
            label: &label,
            task_id: "cleanup-task",
            execution: Some(&execution),
            role: TaskRole::Verifier,
        })
        .unwrap();
    write_record_template(
        &fixture,
        "aiperf-task-runlab1-cleanup-task",
        &"b".repeat(64),
        "sha256:proof",
        "cleanup-task",
    );
    std::fs::write(fixture.join("rm-error"), "").unwrap();
    let reaper = EnvironmentReaper::new(dynamic_clock.clone(), 4, 1_000_000_000);
    let mut pending = factory.open_task(
        &prepared,
        EnvironmentOpenContext {
            reaper: &reaper,
            clock: &dynamic_clock,
            label: &label,
            agent_deadline: None,
        },
        OpenTaskBudget::CurrentV1(Deadline::from_timeout(
            dynamic_clock.clone(),
            Duration::from_secs(30),
        )),
    );
    // Independent test deadlock detection only: the runtime keeps its frozen
    // SimClock, original allowance and original reaper close bound.
    let watchdog: Rc<dyn Clock> = RealClock::new();
    timeout(&watchdog, 10_000_000_000, async {
        while !fixture.join("rm-started").exists() {
            tokio::select! {
                biased;
                result = &mut pending => panic!(
                    "original open settled before refused delete; error={:?}",
                    result.err(),
                ),
                () = tokio::task::yield_now() => {}
            }
        }
        // Original create/observation/binding and a real refused delete occurred.
        // Expire ONLY the original reaper close bound, not a new proof allowance.
        clock.advance_to(1_000_000_000);
        assert_eq!(pending.await.err(), Some(TaskRuntimeError::Uncertain));
        reaper.drain().await;
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "original-close fixture watchdog expired; rm_started={} resource_alive={}",
            fixture.join("rm-started").exists(),
            fixture.join("alive").exists(),
        )
    });
    assert_eq!(reaper.leaked_environments(), 1);
    assert_eq!(
        recorder
            .snapshot()
            .unwrap()
            .history
            .unresolved_resources()
            .count(),
        1
    );
    let binding = root
        .path()
        .join("role")
        .join(binding_name("cleanup-task").unwrap());
    assert!(binding.is_file());
    let bytes = std::fs::read(&binding).unwrap();
    let record = parse_binding(&bytes).unwrap();
    assert_eq!(record.execution, execution);
    assert_eq!(record.run_label, "runlab1");
    for (key, value) in values {
        if *key != "DOCKER_TLS_VERIFY" {
            assert!(
                !String::from_utf8_lossy(&bytes).contains(*value),
                "selectors are not serialized into ownership"
            );
        }
    }
    assert_eq!(read_call(&fixture, 0)[0], "create");
    // Releasing actual original owners simulates process-loss recovery inputs;
    // the resource remains, but no prepared map/recorder is reconstructed.
    drop(prepared);
    drop(factory);
    drop(recorder);
    drop(reaper);
    assert!(fixture.join("alive").exists());
    Some(Interrupted {
        _root: root,
        fixture,
        directory,
        execution,
        clock,
        selection,
        cli,
    })
}

fn new_mechanism(fixture: &Interrupted) -> DockerTaskMechanism {
    let clock: Rc<dyn Clock> = fixture.clock.clone();
    let mechanism = DockerTaskMechanism::with_selection_for_probe(
        clock,
        fixture.selection.clone(),
        &fixture.cli,
    )
    .unwrap();
    assert_eq!(mechanism.preparation_count_for_probe(), 0);
    mechanism
}

#[tokio::test(flavor = "current_thread")]
async fn original_scope_binds_private_run_and_material_before_intent_and_refuses_other_root() {
    let Some(harness) =
        aiperf_eval::docker::task_fixture::harness(aiperf_core::clock::RealClock::new())
    else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let parent = File::open(root.path()).unwrap();
    let directory = artifact_file::create_private_directory_at(&parent, "original").unwrap();
    let other = artifact_file::create_private_directory_at(&parent, "other").unwrap();
    let execution = TrialExecutionContext {
        profile: "model".into(),
        task: "task".into(),
        repetition_index: 0,
        trial: 0,
        generation: 1,
    };
    let recorder =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .unwrap();
    let other_recorder =
        TaskResourceCustodyRecorder::create_new(&other, execution.clone(), TaskRole::Verifier)
            .unwrap();
    let scope = recorder.admission_scope().unwrap();
    let other_scope = other_recorder.admission_scope().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let alias = root.path().join("workspace-alias");
    std::os::unix::fs::symlink(workspace.path(), &alias).unwrap();
    let mut spec = spec("sha256:proof");
    spec.workspace = Some((alias, "/work".into()));
    let label = EnvLabel::new("runlab1").unwrap();
    let admitted = harness
        .mechanism
        .admit(TaskAdmissionRequest {
            topology: None,
            source_install: None,
            spec: &spec,
            label: &label,
            task_id: "scope-task",
            execution: Some(&execution),
            role: TaskRole::Verifier,
        })
        .unwrap();
    let qualified = harness
        .mechanism
        .qualify_preparation(&admitted, Some(&scope))
        .await
        .unwrap();
    assert_eq!(
        recorder.snapshot().unwrap().prefix.records,
        1,
        "binding is durable before create intent"
    );
    assert!(
        read_call(&harness.fixture, 0).is_empty(),
        "qualification starts no task"
    );
    let bytes = read_private(
        &artifact_file::open_regular_file_at(&directory, binding_name("scope-task").unwrap())
            .unwrap(),
    )
    .unwrap();
    let record = parse_binding(&bytes).unwrap();
    assert_eq!(record.execution, execution);
    assert_eq!(record.role, TaskRole::Verifier);
    assert_eq!(record.run_label, "runlab1");
    assert_eq!(record.site, qualified.identity.site);
    assert_eq!(
        record.material_root.unwrap(),
        std::fs::canonicalize(workspace.path()).unwrap()
    );
    assert!(matches!(
        harness
            .mechanism
            .qualify_preparation(&admitted, Some(&other_scope))
            .await,
        Err(TaskRuntimeError::Identity)
    ));
    assert_eq!(other_recorder.snapshot().unwrap().prefix.records, 1);
    assert!(
        !root
            .path()
            .join("other")
            .join(binding_name("scope-task").unwrap())
            .exists()
    );
    assert!(read_call(&harness.fixture, 0).is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn task_writable_workspace_cannot_supply_protected_role_binding() {
    let Some(harness) =
        aiperf_eval::docker::task_fixture::harness(aiperf_core::clock::RealClock::new())
    else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let parent = File::open(root.path()).unwrap();
    let directory = artifact_file::create_private_directory_at(&parent, "role").unwrap();
    let execution = TrialExecutionContext {
        profile: "model".into(),
        task: "task".into(),
        repetition_index: 0,
        trial: 0,
        generation: 1,
    };
    let recorder =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .unwrap();
    let scope = recorder.admission_scope().unwrap();
    let mut spec = spec("sha256:proof");
    spec.workspace = Some((root.path().to_owned(), "/work".into()));
    let label = EnvLabel::new("runlab1").unwrap();
    let admitted = harness
        .mechanism
        .admit(TaskAdmissionRequest {
            topology: None,
            source_install: None,
            spec: &spec,
            label: &label,
            task_id: "exposed-role",
            execution: Some(&execution),
            role: TaskRole::Verifier,
        })
        .unwrap();
    assert!(matches!(
        harness
            .mechanism
            .qualify_preparation(&admitted, Some(&scope))
            .await,
        Err(TaskRuntimeError::Identity)
    ));
    assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
    assert!(
        matches!(
            std::fs::symlink_metadata(root.path().join(AUTHORITY_SOURCE_DIRECTORY)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound
        ),
        "exposed-role refusal must precede reserved authority-source and marker writes"
    );
    assert!(
        !root
            .path()
            .join("role")
            .join(binding_name("exposed-role").unwrap())
            .exists()
    );
    assert!(read_call(&harness.fixture, 0).is_empty());
}

// Bound test observation independently of each row's frozen runtime clock.
async fn observe_recovery_row(
    fixture: &Interrupted,
    row: usize,
    future: impl std::future::Future<Output = ()>,
) {
    let watchdog: Rc<dyn Clock> = RealClock::new();
    timeout(&watchdog, 10_000_000_000, future)
        .await
        .unwrap_or_else(|_| {
            panic!(
                "post-interruption recovery row {row} watchdog expired; resource_alive={}",
                fixture.fixture.join("alive").exists(),
            )
        });
}

#[test]
fn original_binding_and_new_connection_clean_up_without_admission_for_all_selectors() {
    // The admit/open/recovery futures exceed the default test-thread stack;
    // run the body on a dedicated large-stack thread.
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    tokio::task::LocalSet::new()
                        .run_until(async {
                            for (row, values) in [
                                vec![],
                                vec![
                                    ("DOCKER_HOST", "tcp://fixture-daemon:2376"),
                                    ("DOCKER_TLS_VERIFY", "1"),
                                    ("DOCKER_CERT_PATH", "/fixture-certs"),
                                    ("DOCKER_CONFIG", "/fixture-config"),
                                ],
                                vec![
                                    ("DOCKER_HOST", "ssh://fixture-user@fixture-host"),
                                    ("SSH_AUTH_SOCK", "/fixture-agent"),
                                ],
                                vec![
                                    ("DOCKER_CONTEXT", "fixture-context"),
                                    ("DOCKER_HOST", "ssh://fixture-user@fixture-host"),
                                ],
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                let Some(fixture) = interrupted(&values).await else {
                                    return;
                                };
                                observe_recovery_row(&fixture, row, async {
                                    let mechanism = new_mechanism(&fixture);
                                    let mut recovery = TaskResourceCustodyRecovery::open_existing(
                                        &fixture.directory,
                                        &fixture.execution,
                                        TaskRole::Verifier,
                                    )
                                    .unwrap();
                                    let scope = recovery.recovery_scope().unwrap();
                                    let clock: Rc<dyn Clock> = fixture.clock.clone();
                                    let deadline = Deadline::from_timeout(
                                        clock.clone(),
                                        Duration::from_secs(5),
                                    );
                                    let backend =
                                        mechanism.qualify_cleanup(&scope, &deadline).await.unwrap();
                                    std::fs::remove_file(fixture.fixture.join("rm-error")).unwrap();
                                    let closed = recovery
                                        .reconcile(&backend, &clock, &deadline)
                                        .await
                                        .unwrap();
                                    assert_eq!(closed.history.unresolved_resources().count(), 0);
                                    assert!(!fixture.fixture.join("alive").exists());
                                    assert_eq!(mechanism.preparation_count_for_probe(), 0);
                                    let calls =
                                        std::fs::read_to_string(fixture.fixture.join("counter"))
                                            .unwrap()
                                            .trim()
                                            .parse::<usize>()
                                            .unwrap();
                                    for command in ["create", "start", "exec"] {
                                        assert_eq!(
                                            (0..calls)
                                                .filter(|index| read_call(&fixture.fixture, *index)
                                                    [0]
                                                    == command)
                                                .count(),
                                            1,
                                            "recovery starts no additional {command} process"
                                        );
                                    }
                                })
                                .await;
                            }
                        })
                        .await;
                });
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn binding_material_and_daemon_replacement_refuse_without_effect_or_backfill() {
    // The admit/open/recovery futures exceed the default test-thread stack;
    // run the body on a dedicated large-stack thread.
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    tokio::task::LocalSet::new()
                        .run_until(async {
                            for mode in 0..5 {
                                let Some(fixture) = Box::pin(interrupted(&[])).await else {
                                    return;
                                };
                                observe_recovery_row(&fixture, mode, async {
                                    let mechanism = new_mechanism(&fixture);
                                    let mut recovery = TaskResourceCustodyRecovery::open_existing(
                                        &fixture.directory,
                                        &fixture.execution,
                                        TaskRole::Verifier,
                                    )
                                    .unwrap();
                                    let scope = recovery.recovery_scope().unwrap();
                                    let clock: Rc<dyn Clock> = fixture.clock.clone();
                                    let deadline = Deadline::from_timeout(
                                        clock.clone(),
                                        Duration::from_secs(5),
                                    );
                                    let name = binding_name("cleanup-task").unwrap();
                                    let path = fixture._root.path().join("role").join(&name);
                                    let before =
                                        std::fs::read(fixture.fixture.join("counter")).unwrap();
                                    match mode {
                                        0 => {
                                            std::fs::write(
                                                fixture.fixture.join("info.json"),
                                                br#"{"ID":"different-daemon"}"#,
                                            )
                                            .unwrap();
                                            assert!(matches!(
                                                mechanism.qualify_cleanup(&scope, &deadline).await,
                                                Err(TaskRuntimeError::Identity)
                                            ));
                                        }
                                        1 => {
                                            let backend = mechanism
                                                .qualify_cleanup(&scope, &deadline)
                                                .await
                                                .unwrap();
                                            let bytes = std::fs::read(&path).unwrap();
                                            std::fs::rename(&path, path.with_extension("held"))
                                                .unwrap();
                                            artifact_file::write_create_new_at(
                                                &fixture.directory,
                                                &name,
                                                &bytes,
                                            )
                                            .unwrap();
                                            assert!(matches!(
                                                recovery
                                                    .reconcile(&backend, &clock, &deadline)
                                                    .await,
                                                Err(TaskRuntimeError::Identity)
                                            ));
                                        }
                                        2 => {
                                            let bytes = std::fs::read(&path).unwrap();
                                            let binding = parse_binding(&bytes).unwrap();
                                            let root = binding.material_root.unwrap();
                                            std::fs::create_dir(&root).unwrap();
                                            assert!(matches!(
                                                mechanism.qualify_cleanup(&scope, &deadline).await,
                                                Err(TaskRuntimeError::Identity)
                                            ));
                                            std::fs::remove_dir(&root).unwrap();
                                        }
                                        3 => {
                                            let mut record: serde_json::Value =
                                                serde_json::from_slice(
                                                    &std::fs::read(&path).unwrap(),
                                                )
                                                .unwrap();
                                            record["site"] = "docker:unix".into();
                                            std::fs::write(
                                                &path,
                                                serde_json::to_vec(&record).unwrap(),
                                            )
                                            .unwrap();
                                            assert!(matches!(
                                                mechanism.qualify_cleanup(&scope, &deadline).await,
                                                Err(TaskRuntimeError::Identity)
                                            ));
                                        }
                                        _ => {
                                            std::fs::remove_file(&path).unwrap();
                                            let backend = mechanism
                                                .qualify_cleanup(&scope, &deadline)
                                                .await
                                                .unwrap();
                                            assert!(matches!(
                                                recovery
                                                    .reconcile(&backend, &clock, &deadline)
                                                    .await,
                                                Err(TaskRuntimeError::Identity)
                                            ));
                                            assert!(
                                                !path.exists(),
                                                "missing original binding is not backfilled"
                                            );
                                        }
                                    }
                                    assert_eq!(
                                        std::fs::read(fixture.fixture.join("counter")).unwrap(),
                                        before
                                    );
                                    assert!(fixture.fixture.join("alive").exists());
                                })
                                .await;
                            }
                        })
                        .await;
                });
        })
        .unwrap()
        .join()
        .unwrap();
}
