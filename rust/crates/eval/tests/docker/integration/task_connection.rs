// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual fixture-process selection, daemon drift and pre-intent controls.

use crate::docker_integration::mechanism_fixture::{admit, spec};
use crate::execution::task_runtime::TaskMechanism;
use crate::model::wire::task::runtime::HelperMode;
use crate::model::wire::task::runtime::TaskRuntimeError;
use aiperf_eval::docker::task_fixture::{Harness, harness, read_call, write_record_template};
use aiperf_eval::docker::task_mechanism::probe::{ConnectionSelectionProbe, daemon_site};
use std::path::Path;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const MAX_DIAGNOSTIC_BYTES: usize = 64 * 1024;

fn select(harness: &mut Harness, variables: &[(&str, &str)]) {
    let selection = harness
        .mechanism
        .selection_for_probe()
        .with_directory_and_values(&harness.fixture, variables);
    harness.mechanism.replace_selection_for_probe(selection);
    std::fs::write(
        harness.fixture.join("expect-cwd"),
        harness.fixture.as_os_str().as_encoded_bytes(),
    )
    .unwrap();
}

fn counter(fixture: &Path, name: &str) -> usize {
    std::fs::read_to_string(fixture.join(name))
        .unwrap_or_else(|_| "0".into())
        .trim()
        .parse()
        .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn original_context_and_supported_remote_selectors_reach_all_effects() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for variables in [
                vec![],
                vec![
                    ("DOCKER_HOST", "tcp://fixture-daemon:2376"),
                    ("DOCKER_TLS_VERIFY", "1"),
                    ("DOCKER_CERT_PATH", "/fixture-only/certs"),
                    ("DOCKER_CONFIG", "/fixture-only/config"),
                ],
                vec![
                    ("DOCKER_HOST", "ssh://fixture-user@fixture-host"),
                    ("SSH_AUTH_SOCK", "/fixture-only/ssh-agent"),
                ],
                vec![
                    ("DOCKER_CONTEXT", "fixture-ssh-context"),
                    ("DOCKER_HOST", "ssh://fixture-user@fixture-host"),
                    ("SSH_AUTH_SOCK", "/fixture-only/ssh-agent"),
                ],
            ] {
                let Some(mut harness) = harness(aiperf_core::clock::RealClock::new()) else {
                    return;
                };
                select(&mut harness, &variables);
                for (key, file) in [
                    ("DOCKER_HOST", "host"),
                    ("DOCKER_TLS_VERIFY", "tls-verify"),
                    ("DOCKER_CERT_PATH", "cert-path"),
                    ("DOCKER_CONFIG", "config"),
                    ("SSH_AUTH_SOCK", "ssh-sock"),
                ] {
                    let expected = variables
                        .iter()
                        .find_map(|(name, value)| (*name == key).then_some(*value))
                        .unwrap_or("");
                    std::fs::write(harness.fixture.join(format!("expect-{file}")), expected)
                        .unwrap();
                }
                let context = variables
                    .iter()
                    .find_map(|(key, value)| (*key == "DOCKER_CONTEXT").then_some(*value))
                    .unwrap_or(if variables.is_empty() {
                        "fixture-original-context"
                    } else {
                        ""
                    });
                std::fs::write(harness.fixture.join("expect-context"), context).unwrap();
                let spec = spec("sha256:proof");
                let admitted = admit(&harness.mechanism, &spec, "t1").unwrap();
                assert_eq!(
                    counter(&harness.fixture, "connection-counter"),
                    0,
                    "admission stays pure"
                );
                let prepared = harness
                    .mechanism
                    .qualify_preparation(&admitted, None)
                    .await
                    .unwrap();
                assert_eq!(
                    prepared.identity.site,
                    daemon_site("fixture-original-daemon")
                );
                std::fs::write(
                    harness.fixture.join("current-context"),
                    "different-current-context\n",
                )
                .unwrap();
                // Subsequent operations must use the retained qualified selection,
                // not reconstruct it from an ambient selector or descriptive site.
                harness
                    .mechanism
                    .replace_selection_for_probe(ConnectionSelectionProbe::empty());
                write_record_template(
                    &harness.fixture,
                    "aiperf-task-runlab1-t1",
                    &"b".repeat(64),
                    "sha256:proof",
                    "t1",
                );
                let created = harness.mechanism.create(&prepared).await.unwrap();
                assert_eq!(created.identity.site, prepared.identity.site);
                assert!(
                    harness
                        .mechanism
                        .inspect(&created.identity)
                        .await
                        .unwrap()
                        .is_ready
                );
                let mut helper = harness
                    .mechanism
                    .open_helper_stream(&created.identity, HelperMode::CommandV2)
                    .await
                    .unwrap();
                helper
                    .input
                    .write_all(b"held-original-connection")
                    .await
                    .unwrap();
                helper.input.flush().await.unwrap();
                // ChildStdin shutdown does not close its Unix pipe. Release
                // only stdin; retain this process's output/status/custody.
                drop(helper.input);
                let mut received = Vec::new();
                helper.output.read_to_end(&mut received).await.unwrap();
                assert_eq!(received, b"held-original-connection");
                assert!(helper.completion.await.unwrap().is_success);
                assert!(
                    harness
                        .mechanism
                        .delete(&created.identity)
                        .await
                        .unwrap()
                        .is_absent
                );
                let probes = counter(&harness.fixture, "connection-counter");
                assert!(
                    probes > 1,
                    "each new CLI constructor reproves actual daemon identity"
                );
                let context_probes = (0..probes)
                    .filter(|index| {
                        std::fs::read_to_string(
                            harness
                                .fixture
                                .join("connection-calls")
                                .join(index.to_string()),
                        )
                        .unwrap()
                        .starts_with("context\n")
                    })
                    .count();
                assert_eq!(context_probes, usize::from(variables.is_empty()));
                assert!(read_call(&harness.fixture, 0).starts_with(&["create".into()]));
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn daemon_drift_refuses_create_inspect_attach_and_delete_before_effect() {
    let Some(mut harness) = harness(aiperf_core::clock::RealClock::new()) else {
        return;
    };
    select(&mut harness, &[]);
    let spec = spec("sha256:proof");
    let admitted = admit(&harness.mechanism, &spec, "t1").unwrap();
    let prepared = harness
        .mechanism
        .qualify_preparation(&admitted, None)
        .await
        .unwrap();
    std::fs::write(
        harness.fixture.join("info.json"),
        r#"{"ID":"different-daemon"}"#,
    )
    .unwrap();
    assert_eq!(
        harness.mechanism.create(&prepared).await.err(),
        Some(TaskRuntimeError::Identity)
    );
    assert_eq!(counter(&harness.fixture, "counter"), 0);
    std::fs::remove_file(harness.fixture.join("info.json")).unwrap();
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        "sha256:proof",
        "t1",
    );
    let created = harness.mechanism.create(&prepared).await.unwrap();
    let before = counter(&harness.fixture, "counter");
    let mut hidden_tail = br#"{"ID":"fixture-original-daemon"}"#.to_vec();
    hidden_tail.resize(MAX_DIAGNOSTIC_BYTES, b' ');
    hidden_tail.extend_from_slice(b"non-JSON tail");
    for response in [br#"{"ID":"different-daemon"}"#.to_vec(), hidden_tail] {
        std::fs::write(harness.fixture.join("info.json"), response).unwrap();
        assert_eq!(
            harness.mechanism.inspect(&created.identity).await.err(),
            Some(TaskRuntimeError::Identity)
        );
        assert_eq!(
            harness
                .mechanism
                .open_helper_stream(&created.identity, HelperMode::CommandV2)
                .await
                .err(),
            Some(TaskRuntimeError::Identity)
        );
        assert_eq!(
            harness.mechanism.delete(&created.identity).await.err(),
            Some(TaskRuntimeError::Identity)
        );
        assert_eq!(counter(&harness.fixture, "counter"), before);
        assert!(
            harness.fixture.join("alive").exists(),
            "drift or incomplete proof never authorizes deletion"
        );
    }
    std::fs::remove_file(harness.fixture.join("info.json")).unwrap();
    assert!(
        harness
            .mechanism
            .delete(&created.identity)
            .await
            .unwrap()
            .is_absent
    );
}

#[tokio::test(flavor = "current_thread")]
async fn actual_daemon_qualification_precedes_the_first_durable_intent() {
    use crate::execution::{
        Deadline,
        task_custody::recording::TaskResourceCustodyRecorder,
        task_runtime::{EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest},
    };
    use crate::model::wire::task::runtime::{TaskRole, TrialExecutionContext};
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use aiperf_workloads::agent::api::environment::{
        EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
    };
    use std::{fs::File, rc::Rc, time::Duration};

    tokio::task::LocalSet::new()
        .run_until(async {
            let mut exact_info = br#"{"ID":"fixture-original-daemon"}"#.to_vec();
            exact_info.resize(MAX_DIAGNOSTIC_BYTES, b' ');
            let mut hidden_tail = exact_info.clone();
            hidden_tail.extend_from_slice(b"non-JSON tail");
            let mut oversized_json = exact_info.clone();
            oversized_json.push(b' ');
            let mut exact_context = b"fixture-original-context".to_vec();
            exact_context.resize(MAX_DIAGNOSTIC_BYTES, b'\n');
            let mut hidden_context_tail = exact_context.clone();
            hidden_context_tail.extend_from_slice(b"foreign\ncontext");
            for (response, context, qualifies) in [
                (None, None, true),
                (Some(br#"{"ID":""}"#.to_vec()), None, false),
                (Some(br#"{"ID":5}"#.to_vec()), None, false),
                (Some(br#"{"ID":"opaque"} trailing"#.to_vec()), None, false),
                (Some(exact_info), None, true),
                (Some(hidden_tail), None, false),
                (Some(oversized_json), None, false),
                (None, Some(exact_context), true),
                (None, Some(hidden_context_tail), false),
            ] {
                let Some(mut harness) = harness(aiperf_core::clock::RealClock::new()) else {
                    return;
                };
                select(&mut harness, &[]);
                if let Some(response) = response {
                    std::fs::write(harness.fixture.join("info.json"), response).unwrap();
                }
                if let Some(context) = context {
                    std::fs::write(harness.fixture.join("current-context"), context).unwrap();
                }
                if qualifies {
                    // Stop after the actual first resource call: this control
                    // proves intent ordering, not helper/context qualification.
                    std::fs::write(harness.fixture.join("create-error"), "").unwrap();
                }
                let root = tempfile::tempdir().unwrap();
                let directory = File::open(root.path()).unwrap();
                let execution = TrialExecutionContext {
                    profile: "model".into(),
                    task: "task".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 1,
                };
                let recorder = TaskResourceCustodyRecorder::create_new(
                    &directory,
                    execution.clone(),
                    TaskRole::Verifier,
                )
                .unwrap();
                let mechanism = Rc::new(harness.mechanism);
                let factory =
                    EvalTaskFactory::new(mechanism).with_resource_custody(recorder.clone());
                let spec = spec("sha256:proof");
                let label = EnvLabel::new("runlab1").unwrap();
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "t1",
                        role: TaskRole::Verifier,
                        execution: Some(&execution),
                    })
                    .unwrap();
                write_record_template(
                    &harness.fixture,
                    "aiperf-task-runlab1-t1",
                    &"b".repeat(64),
                    "sha256:proof",
                    "t1",
                );
                assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
                let opened = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                            clock.clone(),
                            Duration::from_secs(5),
                        )),
                    )
                    .await;
                if qualifies {
                    assert_eq!(opened.err(), Some(TaskRuntimeError::Transport));
                    let bytes =
                        std::fs::read_to_string(root.path().join("task-custody.jsonl")).unwrap();
                    let intent: serde_json::Value =
                        serde_json::from_str(bytes.lines().nth(1).unwrap()).unwrap();
                    assert_eq!(
                        intent["event"]["identity"]["site"],
                        daemon_site("fixture-original-daemon")
                    );
                    assert_eq!(intent["event"]["kind"], "create_intent");
                    assert_eq!(read_call(&harness.fixture, 0)[0], "create");
                } else {
                    assert_eq!(opened.err(), Some(TaskRuntimeError::Identity));
                    assert_eq!(
                        recorder.snapshot().unwrap().prefix.records,
                        1,
                        "no create intent for unqualified daemon"
                    );
                    assert_eq!(counter(&harness.fixture, "counter"), 0);
                }
                reaper.drain().await;
                assert_eq!(reaper.leaked_environments(), 0);
            }
        })
        .await;
}
