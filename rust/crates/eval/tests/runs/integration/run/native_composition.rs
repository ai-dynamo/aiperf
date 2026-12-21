// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native single-trial socket, filesystem and cancellation composition proofs.

use crate::capture::run_config::EvalRunConfig;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::runs::run::{
    bind_direct_trial_custody_for_probe as bind_direct_trial_custody, cleanup, run, run_task,
};
use aiperf_eval::runs::trial::{HarborWorker, LocalProvider, task_runtime_plan};
use serde_json::Value;
use sha2::Digest as _;
use std::rc::Rc;

fn config(context_tokens: Option<u32>) -> EvalRunConfig {
    let mut limits = serde_json::json!({ "model_calls": 4 });
    if let Some(context_tokens) = context_tokens {
        limits["context_tokens"] = serde_json::json!(context_tokens);
    }
    serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": { "kind": "instruction", "instruction": "Call echo twice, then submit." },
        "endpoint_profiles": {
            "echo": { "urls": ["http://127.0.0.1:8000/v1"], "model": "m", "streaming": true }
        },
        "agent": {
            "kind": "native",
            "preset": "echo",
            "limits": limits,
            "sampling": { "temperature": 0.0, "max_output_tokens": 128 }
        }
    }))
    .expect("the document parses")
}

/// The direct driver's selector connection: the default Docker
/// composition binds the trial's owned root for resource custody; the
/// ephemeral fake provider binds no journal.
#[tokio::test(flavor = "current_thread")]
async fn docker_selector_connects_trial_custody_and_fake_binds_none() {
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let state = FakeContainerState::new(FakeScript::default());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let trial_root = tempfile::tempdir().unwrap();

            let mut services = worker.services(&clock);
            bind_direct_trial_custody(
                &mut services,
                &LocalProvider::docker_task_source(),
                trial_root.path(),
            );
            assert_eq!(
                services.custody_directory.as_deref(),
                Some(trial_root.path())
            );

            let mut services = worker.services(&clock);
            bind_direct_trial_custody(
                &mut services,
                &LocalProvider::Fake(state),
                trial_root.path(),
            );
            assert!(services.custody_directory.is_none());
            worker.close().await;
        })
        .await;
}

/// The direct driver's default composition — a plain factory with no
/// caller-attached recorder, exactly what run_task composes for the
/// Docker provider — binds the trial root through the selector
/// connection, so a retained environment recreated A→B→C (B an
/// unlabelled superseded middle generation no label sweep owns) is
/// deleted by ID at close and every transition is journaled. The fake
/// mechanism stands in for provider I/O; no Docker qualification is
/// claimed. With the selector connection absent the same flow still
/// reaches close, but only the current generation is deleted — the
/// missing superseded deletions are the behavioral discriminator.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn direct_docker_composition_binds_custody_and_closes_every_superseded_generation() {
    use crate::model::wire::task::protocol::CommandPurpose;
    use crate::model::wire::task::runtime::{TaskRole, TrialExecutionContext};
    use aiperf_eval::execution::task_runtime::EvalTaskFactory;
    use aiperf_eval::execution::task_runtime::test_support::FakeMechanism;
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
    use std::time::Duration;
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let state = FakeContainerState::new(FakeScript::default());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state), &clock, None).unwrap();
            let mechanism = Rc::new(FakeMechanism::new());
            // The composition under test: the factory itself carries no
            // custody recorder; only the caller's selector connection may
            // bind one.
            let factory = EvalTaskFactory::new(mechanism.clone());
            let trial_root = tempfile::tempdir().unwrap();
            let execution = TrialExecutionContext {
                profile: "p".into(),
                task: "a".into(),
                repetition_index: 0,
                trial: 0,
                generation: 0,
            };
            let mut services = worker.services(&clock);
            services.factory = &factory;
            services.execution = Some(&execution);
            bind_direct_trial_custody(
                &mut services,
                &LocalProvider::docker_task_source(),
                trial_root.path(),
            );
            let spec = aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(),
                image: "fixture".into(),
                workdir: "/work".into(),
                environment: Default::default(),
                secret_environment: Default::default(),
                network_lease: "none".into(),
                user: Some("0".into()),
                cpus: None,
                memory_bytes: None,
                workspace: None,
            };
            let opened =
                aiperf_eval::runs::trial::open_task(&services, &spec, TaskRole::Agent, None, None)
                    .await
                    .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = aiperf_eval::execution::Deadline::from_timeout(
                clock.clone(),
                Duration::from_secs(5),
            );
            // A retained environment recreated twice: A→B→C, each
            // transition followed by a command on the live generation.
            for recreate in [false, true, true] {
                if recreate {
                    mechanism.recreate_unretired();
                }
                let command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["true".into()])
                    .unwrap();
                opened
                    .task
                    .start(command, &limit)
                    .await
                    .unwrap()
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap();
            }
            opened.task.quiesce_agent(&limit).await.unwrap();
            let aiperf_eval::execution::task_runtime::OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            guard.close().await.unwrap();
            // Behavioral proof first: the mechanism records deletes only
            // from explicit delete calls (no label sweep exists here), so
            // every superseded generation — the unlabelled middle B
            // included — was deleted by ID from custody before the
            // current generation's own release.
            let deleted = mechanism.deleted_targets();
            assert_eq!(deleted.len(), 3, "{deleted:?}");
            assert_eq!(deleted[0].generation, "fake-generation-1");
            assert_eq!(deleted[1].generation, "fake-recreation-1");
            assert_eq!(deleted[2].generation, "fake-recreation-2");
            drop(task);
            drop(windows);
            // Only after the close behavior is proven: the per-role
            // journal exists and recorded both recreate transitions.
            let custody_file = trial_root
                .path()
                .join("custody/gen-0/agent/task-custody.jsonl");
            let journal = std::fs::read_to_string(&custody_file).unwrap();
            assert_eq!(journal.matches("\"recreated\"").count(), 2, "{journal}");
            worker.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn direct_verify_cancellation_preserves_frozen_evidence_without_grade() {
    use crate::model::wire::policy::PhaseNetwork;
    use aiperf_core::digest::artifact_digest::ArtifactDigest;
    use aiperf_eval::execution::task::harbor::TaskManifest;
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
    use serde_json::json;
    use sha2::{Digest as _, Sha256};
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    tokio::task::LocalSet::new()
        .run_until(async {
        for verify in ["fresh", "in_place"] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let model = tokio::task::spawn_local(async move {
                // Shell protocol 2 requires consecutive submit confirmations.
                for (index, tool, arguments) in [
                    (0, "bash", r#"{"command":"write answer.txt 42"}"#),
                    (1, "submit", "{}"),
                    (2, "submit", "{}"),
                ] {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut head = Vec::new();
                    while !head.ends_with(b"\r\n\r\n") {
                        assert!(head.len() < 64 * 1024);
                        head.push(stream.read_u8().await.unwrap());
                    }
                    let head = String::from_utf8(head).unwrap();
                    let length = head
                        .lines()
                        .filter_map(|line| line.split_once(':'))
                        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                        .unwrap()
                        .1
                        .trim()
                        .parse::<usize>()
                        .unwrap();
                    assert!(length < 1024 * 1024);
                    let mut body = vec![0; length];
                    stream.read_exact(&mut body).await.unwrap();
                    let request: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(request["stream"], true);
                    let call = json!({
                        "id": format!("completion-{index}"),
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "m",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": format!("call-{index}"),
                                    "type": "function",
                                    "function": {"name": tool, "arguments": arguments}
                                }]
                            },
                            "finish_reason": null
                        }]
                    });
                    let terminal = json!({
                        "id": format!("completion-{index}"),
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "m",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                    });
                    let response = format!("data: {call}\n\ndata: {terminal}\n\ndata: [DONE]\n\n").into_bytes();
                    let header = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", response.len());
                    stream.write_all(header.as_bytes()).await.unwrap();
                    stream.write_all(&response).await.unwrap();
                    stream.shutdown().await.unwrap();
                }
            });
            let task_root = tempfile::tempdir().unwrap();
            std::fs::create_dir(task_root.path().join("environment")).unwrap();
            std::fs::create_dir(task_root.path().join("tests")).unwrap();
            let image_bytes = serde_json::to_vec(&json!({"task":"verify-cancel", "files":{"answer.txt":"41"}})).unwrap();
            let expected_image = format!("sha256:{:x}", Sha256::digest(&image_bytes));
            std::fs::write(task_root.path().join("environment/fake-image.json"), &image_bytes).unwrap();
            std::fs::write(task_root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(task_root.path().join("tests/fake-expect.json"), br#"{"answer.txt":"42"}"#).unwrap();
            let digest = ArtifactDigest::from_bytes(b"verify-cancel");
            let task = BoundHarborTask::synthetic(TaskManifest {
                name: "verify-cancel".into(),
                ordinal: 0,
                dataset_name: "fake-dataset".into(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".into(),
                user: None,
                verifier_user: None,
                environment: Default::default(),
                verifier_environment: Default::default(),
                resources: None,
                agent_network: PhaseNetwork::NoNetwork,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            }, "Change answer.txt to 42, then submit.", task_root);
            let configured: EvalRunConfig = serde_json::from_value(json!({
                "schema": "aiperf.eval/1",
                "dataset": {
                    "kind": "harbor",
                    "lock": "/unused/lock.json",
                    "tasks": ["verify-cancel"],
                    "max_source_bytes": 1048576,
                    "max_source_entries": 100
                },
                "endpoint_profiles": {"m": {
                    "urls": [format!("http://{address}/v1")],
                    "model": "m",
                    "streaming": true
                }},
                "agent": {
                    "kind": "native",
                    "preset": "aiperf-shell-v1",
                    "limits": {"model_calls": 4, "wall_time_seconds": 60.0},
                    "sampling": {"temperature": 0.0, "max_output_tokens": 128}
                },
                "sandbox": {"verify": verify, "verifier_egress": "none"},
                "capture": {"raw": true}
            })).unwrap();
            let state = FakeContainerState::new(FakeScript::default());
            let verifier_started = state.block_next_verifier();
            let provider = LocalProvider::Fake(state.clone());
            let root = tempfile::tempdir().unwrap();
            let output = root.path().join("run");
            let cancellation = RunCancellation::new();
            let mut execution = Box::pin(run_task(&configured, &task, &output, &provider, &cancellation));
            let phase = std::cell::Cell::new("waiting_for_verifier_entry");
            let result = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                tokio::select! {
                    result = &mut execution => match result {
                        Err(error) => panic!("run ended before verifier entry ({verify}): {error:#}"),
                        Ok(_) => panic!("run completed before verifier entry ({verify}): {:?}", state.log()),
                    },
                    started = verifier_started => started.unwrap(),
                }
                cancellation.cancel();
                phase.set("settling_after_cancellation");
                execution.await
            }).await.unwrap_or_else(|_| {
                panic!("verifier cancellation test timed out: verify={verify}, phase={}, state={:?}", phase.get(), state.log())
            });
            let summary = result.unwrap();
            model.await.unwrap();
            assert!(matches!(summary.stop, Some(aiperf_core::model::agent::stop::AgentStopReason::Submitted)));
            assert_eq!(summary.reward, None, "{verify}");
            assert!(matches!(summary.verification, Some(crate::model::wire::trial::record::VerifyRecord::NotRun {})));
            assert_eq!(summary.records_written, 3);
            assert_eq!(state.live_containers(), 0, "{verify}");
            let log = state.log();
            assert_eq!(log.iter().filter(|entry| entry.as_str() == "freeze:verify-cancel").count(), usize::from(verify == "fresh"));
            assert!(!log.iter().any(|entry| entry == "verify:verify-cancel"), "{log:?}");
            let trial = output.join("trials/m/verify-cancel/rep-0/trial-0");
            let document: Value = serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
            let original: crate::model::wire::agent_stage::AgentStageRecord = serde_json::from_slice(&std::fs::read(trial.join("agent-stage.json")).unwrap()).unwrap();
            assert_eq!(original.task.name, "verify-cancel");
            assert_eq!(original.execution.task, "verify-cancel");
            assert_eq!(serde_json::to_value(&original.artifact_capture).unwrap(), document["artifact_capture"]);
            assert_eq!(serde_json::to_value(&original.image_id).unwrap(), document["image_id"]);
            assert_eq!(document["image_id"], expected_image);
            if verify == "fresh" {
                assert_eq!(document["verification_authority"], "frozen_patch");
                let expected_patch = b"fake-patch v1\nanswer.txt\t3432\n";
                assert_eq!(std::fs::read(trial.join("patch.diff")).unwrap(), expected_patch);
                assert_eq!(document["base_commit"], "fa4efa4efa4efa4efa4efa4efa4efa4efa4efa4e");
                assert_eq!(document["base_tree"], "7ee07ee07ee07ee07ee07ee07ee07ee07ee07ee0");
                assert_eq!(document["patch"]["path"], "patch.diff");
                assert_eq!(document["patch"]["bytes"], expected_patch.len() as u64);
                assert_eq!(document["patch"]["sha256"], format!("{:x}", Sha256::digest(expected_patch)));
            } else {
                assert_eq!(document["verification_authority"], "live_environment");
                assert!(document["base_commit"].is_null());
                assert!(document["base_tree"].is_null());
                assert!(document["patch"].is_null());
                assert!(!trial.join("patch.diff").exists());
            }
            assert_eq!(document["verification"], json!({"kind":"not_run"}));
            assert_eq!(document["completion"], json!({
                "schema": "aiperf.eval.terminal-completion/1",
                "disposition": "interrupted",
            }));
            aiperf_eval::runs::reporting::write_report(&output).unwrap();
            let report: Value = serde_json::from_slice(&std::fs::read(output.join("report.json")).unwrap()).unwrap();
            assert_eq!(report["profiles"]["m"]["complete"], false);
            assert_eq!(report["profiles"]["m"]["completion"], "incomplete");
            assert_eq!(report["profiles"]["m"]["excluded"], 1);
            assert_eq!(report["profiles"]["m"]["unscored"], 0);
            assert!(document["reward"].is_null());
            assert_eq!(document["stop"], "submitted");
            assert!(!document["trajectory"].is_null());
            assert_eq!(document["leaked_environments"], 0);
            assert!(!trial.join("verifier").exists());
            assert!(trial.join("raw.jsonl").is_file());
            assert_eq!(std::fs::read_to_string(trial.join("records.jsonl")).unwrap().lines().count(), 3);
        }
    }).await;
}

#[test]
fn cleanup_owner_requires_original_plan_config_and_exclusive_lock() {
    use aiperf_eval::runs::run_plan::ownership::DirectRunOwner;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("plan.json");
    let plan = serde_json::json!({"schema":"aiperf.eval/2", "dataset":{"kind":"local"}, "runtime":{"backend":"kubernetes"}});
    aiperf_core::fsio::artifact_file::write_create_new(&path, &serde_json::to_vec(&plan).unwrap())
        .unwrap();
    let configured = config(None);
    let owner = DirectRunOwner::acquire(root.path()).unwrap();
    assert!(
        DirectRunOwner::acquire(root.path()).is_err(),
        "live writer must be fenced"
    );
    assert!(
        owner.validate_cleanup(&configured).is_err(),
        "an unrecorded binding cannot be inferred"
    );
    owner.bind_cleanup(&configured).unwrap();
    owner.validate_cleanup(&configured).unwrap();
    assert!(
        owner.bind_cleanup(&configured).is_err(),
        "binding is create-new"
    );
    let mut changed = configured.clone();
    changed.agent.limits.model_calls = Some(9);
    assert!(owner.validate_cleanup(&changed).is_err());
    let binding = root.path().join("task-cleanup-binding.json");
    let mut value: Value = serde_json::from_slice(&std::fs::read(&binding).unwrap()).unwrap();
    assert!(value.get("config_digest").is_some());
    assert!(value.get("plan_digest").is_some());
    assert!(
        value.get("config").is_none(),
        "no resolved config/credential payload is retained"
    );
    value["unknown"] = Value::Bool(true);
    std::fs::write(&binding, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(
        owner.validate_cleanup(&configured).is_err(),
        "unknown binding fields refuse"
    );
    value.as_object_mut().unwrap().remove("unknown");
    std::fs::write(&binding, serde_json::to_vec(&value).unwrap()).unwrap();
    std::fs::write(
        &path,
        format!("{}\n", serde_json::to_string(&plan).unwrap()),
    )
    .unwrap();
    assert!(
        owner.validate_cleanup(&configured).is_err(),
        "even byte-level plan mutation refuses"
    );
    drop(owner);
    assert!(DirectRunOwner::acquire(root.path()).is_ok());
}

#[cfg(unix)]
#[test]
fn cleanup_owner_refuses_symlink_plan_or_binding() {
    use aiperf_eval::runs::run_plan::ownership::DirectRunOwner;
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("protected.json");
    std::fs::write(&source, b"{}").unwrap();
    symlink(&source, root.path().join("plan.json")).unwrap();
    assert!(DirectRunOwner::acquire(root.path()).is_err());
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join("plan.json"),
        br#"{"schema":"aiperf.eval/2","runtime":{"backend":"kubernetes"}}"#,
    )
    .unwrap();
    let owner = DirectRunOwner::acquire(root.path()).unwrap();
    symlink(&source, root.path().join("task-cleanup-binding.json")).unwrap();
    assert!(owner.validate_cleanup(&config(None)).is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn direct_task_agent_cancellation_fences_freeze_and_preserves_capture() {
    use crate::model::wire::policy::PhaseNetwork;
    use aiperf_core::digest::artifact_digest::ArtifactDigest;
    use aiperf_eval::execution::task::harbor::TaskManifest;
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
    use serde_json::json;
    use tokio::io::AsyncReadExt as _;

    tokio::task::LocalSet::new()
        .run_until(async {
            let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = server.local_addr().unwrap();
            let (started, observed) = tokio::sync::oneshot::channel();
            let upstream = tokio::task::spawn_local(async move {
                let (mut stream, _) = server.accept().await.unwrap();
                let mut byte = [0];
                stream.read_exact(&mut byte).await.unwrap();
                started.send(()).unwrap();
                let mut remaining = Vec::new();
                stream.read_to_end(&mut remaining).await.unwrap();
            });
            let task_root = tempfile::tempdir().unwrap();
            std::fs::create_dir(task_root.path().join("environment")).unwrap();
            std::fs::create_dir(task_root.path().join("tests")).unwrap();
            std::fs::write(
                task_root.path().join("environment/fake-image.json"),
                br#"{"task":"agent-cancel","files":{"answer.txt":"41"}}"#,
            ).unwrap();
            std::fs::write(task_root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(task_root.path().join("tests/fake-expect.json"), br#"{"answer.txt":"42"}"#).unwrap();
            let digest = ArtifactDigest::from_bytes(b"agent-cancel");
            let task = BoundHarborTask::synthetic(TaskManifest {
                name: "agent-cancel".into(),
                ordinal: 0,
                dataset_name: "fake-dataset".into(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".into(),
                user: None,
                verifier_user: None,
                environment: Default::default(),
                verifier_environment: Default::default(),
                resources: None,
                agent_network: PhaseNetwork::NoNetwork,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            }, "Change answer.txt to 42, then submit.", task_root);
            let configured: EvalRunConfig = serde_json::from_value(json!({
                "schema": "aiperf.eval/1",
                "dataset": {"kind":"harbor", "lock":"/unused/lock.json", "tasks":["agent-cancel"], "max_source_bytes":1048576, "max_source_entries":100},
                "endpoint_profiles": {"m": {"urls":[format!("http://{address}/v1")], "model":"m", "streaming":true}},
                "agent": {"kind":"native", "preset":"aiperf-shell-v1", "limits":{"model_calls":4, "wall_time_seconds":60.0}, "sampling":{"temperature":0.0, "max_output_tokens":128}},
                "sandbox": {"verify":"fresh", "verifier_egress":"none"},
                "capture": {"raw":true}
            })).unwrap();
            let state = FakeContainerState::new(FakeScript::default());
            let provider = LocalProvider::Fake(state.clone());
            let root = tempfile::tempdir().unwrap();
            let output = root.path().join("cancelled-task");
            let cancellation = RunCancellation::new();
            let execution = Box::pin(run_task(&configured, &task, &output, &provider, &cancellation));
            let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                tokio::join!(execution, async {
                    observed.await.unwrap();
                    cancellation.cancel();
                })
            }).await.expect("agent cancellation must settle");
            let summary = result.unwrap();
            upstream.await.unwrap();
            assert!(matches!(summary.stop, Some(aiperf_core::model::agent::stop::AgentStopReason::Cancelled { .. })));
            assert_eq!(summary.reward, None);
            assert!(matches!(summary.verification, Some(crate::model::wire::trial::record::VerifyRecord::NotRun {})));
            assert_eq!(summary.records_written, 1);
            assert_eq!(state.live_containers(), 0);
            let log = state.log();
            assert!(!log.iter().any(|entry| entry.starts_with("freeze:") || entry.starts_with("verify:")), "{log:?}");
            let trial = output.join("trials/m/agent-cancel/rep-0/trial-0");
            let document: Value = serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
            assert_eq!(document["verification"], json!({"kind":"not_run"}));
            assert!(document["reward"].is_null());
            assert!(document["patch"].is_null());
            assert!(!trial.join("patch.diff").exists());
            assert!(!trial.join("verifier").exists());
            assert!(trial.join("raw.jsonl").is_file());
            assert_eq!(std::fs::read_to_string(trial.join("records.jsonl")).unwrap().lines().count(), 1);
            // The written closure records the interruption, so the report does
            // not claim a complete run beside the cancelled exit.
            assert_eq!(
                document["completion"],
                json!({
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted"
                })
            );
            let run = aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap();
            assert_eq!(
                run.journal_complete,
                Some(false),
                "an operator-interrupted seed run is not complete"
            );
            assert_eq!(
                run.profiles["m"].tasks[0].repetitions[0].classification,
                crate::model::report::classification::TrialClassification::Excluded {
                    reason: crate::model::report::classification::ExclusionReason::Cancelled,
                }
            );
            aiperf_eval::runs::reporting::write_report(&output).unwrap();
            let report: Value = serde_json::from_slice(
                &std::fs::read(output.join("report.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                report["profiles"]["m"]["complete"],
                json!(false),
                "a cancelled run must not report complete: {}",
                report["profiles"]["m"]
            );
            assert_eq!(report["profiles"]["m"]["excluded"], json!(1));
        }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn direct_cancellation_settles_inflight_model_and_publishes_raw_without_reward() {
    use tokio::io::AsyncReadExt as _;
    tokio::task::LocalSet::new()
        .run_until(async {
            let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = server.local_addr().unwrap().port();
            let (started, observed) = tokio::sync::oneshot::channel();
            let upstream = tokio::task::spawn_local(async move {
                let (mut stream, _) = server.accept().await.unwrap();
                let mut byte = [0];
                stream.read_exact(&mut byte).await.unwrap();
                started.send(()).unwrap();
                let mut remaining = Vec::new();
                stream.read_to_end(&mut remaining).await.unwrap();
            });
            let mut configured = config(None);
            configured.endpoint_profiles.get_mut("echo").unwrap().urls =
                vec![format!("http://127.0.0.1:{port}/v1")];
            configured.capture =
                Some(serde_json::from_value(serde_json::json!({"raw":true})).unwrap());
            let root = tempfile::tempdir().unwrap();
            let output = root.path().join("cancelled");
            let cancellation = RunCancellation::new();
            let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                tokio::join!(run(&configured, &output, &cancellation), async {
                    observed.await.unwrap();
                    cancellation.cancel();
                })
            })
            .await
            .unwrap();
            let summary = result.unwrap();
            assert!(matches!(
                summary.stop,
                Some(aiperf_core::model::agent::stop::AgentStopReason::Cancelled { .. })
            ));
            assert_eq!(summary.reward, None);
            assert_eq!(summary.records_written, 1);
            upstream.await.unwrap();
            let trial = output.join("trials/echo/instruction/rep-0/trial-0");
            assert!(trial.join("raw.jsonl").is_file());
            assert_eq!(
                std::fs::read_to_string(trial.join("records.jsonl"))
                    .unwrap()
                    .lines()
                    .count(),
                1
            );
            let document: Value =
                serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
            assert!(document["reward"].is_null());
            assert_eq!(
                document["completion"],
                serde_json::json!({
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted",
                })
            );
            let run = aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap();
            assert_eq!(
                run.journal_complete,
                Some(false),
                "an operator-interrupted instruction run is not complete"
            );
            aiperf_eval::runs::reporting::write_report(&output).unwrap();
            let report: Value =
                serde_json::from_slice(&std::fs::read(output.join("report.json")).unwrap())
                    .unwrap();
            assert_eq!(report["profiles"]["echo"]["complete"], false);
            assert_eq!(report["profiles"]["echo"]["completion"], "incomplete");
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn direct_kubernetes_run_refuses_unsupported_networks_before_any_effects() {
    use crate::model::wire::policy::PhaseNetwork;
    use aiperf_eval::execution::task::harbor::TaskManifest;
    for verify in ["fresh", "in_place"] {
        let configured: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/2",
            "dataset": {"kind":"local", "path":"/unused/task"},
            "endpoint_profiles": {"m":{"urls":["http://127.0.0.1:9/v1"], "model":"m", "streaming":true}},
            "agent": {"kind":"native", "preset":"aiperf-shell-v1", "limits":{"wall_time_seconds":600.0}, "sampling":{"temperature":0.0, "max_output_tokens":64}},
            "sandbox": {"backend":"kubernetes", "verify":verify, "verifier_egress":"authored",
                "kubernetes": {"context":"test-context", "namespace":"eval-test", "prepared_images":"prepared.json",
                    "helper":{"image":{"schema":"aiperf.eval.registry-image/1", "repository":"registry.example.test/helper",
                        "manifest_digest":format!("sha256:{}", "a".repeat(64)), "config_digest":format!("sha256:{}", "b".repeat(64)),
                        "platform":{"os":"linux", "architecture":"amd64"}}, "binary_sha256":"c".repeat(64)}}}
        })).unwrap();
        configured.validate().unwrap();
        let cleanup_root = tempfile::tempdir().unwrap();
        std::fs::write(
            cleanup_root.path().join("plan.json"),
            br#"{"schema":"aiperf.eval/2","runtime":{"backend":"kubernetes"}}"#,
        )
        .unwrap();
        let cleanup_error = cleanup::cleanup_task_custody(
            &configured,
            cleanup_root.path(),
            &LocalProvider::docker_task_source(),
        )
        .await
        .unwrap_err();
        assert!(
            cleanup_error
                .to_string()
                .contains("task-cleanup-binding.json"),
            "{cleanup_error:#}"
        );
        assert_eq!(
            std::fs::read_dir(cleanup_root.path()).unwrap().count(),
            1,
            "cleanup cannot create a journal, task, model capture or output on missing binding"
        );
        let budgets = configured.resolve_budgets(None).unwrap();
        let runtime = task_runtime_plan(&configured, &budgets).unwrap();
        assert_eq!(
            runtime["startup"],
            serde_json::json!({"profile":"kubernetes_root_entrypoint", "identity":{"uid":0,"gid":0}})
        );
        let root = tempfile::tempdir().unwrap();
        let digest =
            aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"direct-network");
        let task = BoundHarborTask::synthetic(
            TaskManifest {
                name: "direct-network".into(),
                ordinal: 0,
                dataset_name: "direct".into(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/workspace".into(),
                user: None,
                verifier_user: None,
                environment: Default::default(),
                verifier_environment: Default::default(),
                resources: None,
                agent_network: PhaseNetwork::NoNetwork,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "must not execute",
            root,
        );
        let output = tempfile::tempdir().unwrap();
        // Refusal precedes credentials, run-directory creation, model IO and
        // even constructing the supplied Docker provider (no fallback).
        let error = run_task(
            &configured,
            &task,
            output.path(),
            &LocalProvider::docker_task_source(),
            &RunCancellation::new(),
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Kubernetes phase networks must equal the isolation"),
            "{error:#}"
        );
        assert_eq!(std::fs::read_dir(output.path()).unwrap().count(), 0);
    }
}

/// A validated Open Lab config reaching the public bound-task driver is
/// refused with an error before any effect, never a planning panic.
#[tokio::test(flavor = "current_thread")]
async fn direct_run_refuses_openlab_dataset_before_any_effects() {
    use crate::model::wire::policy::PhaseNetwork;
    use aiperf_eval::execution::task::harbor::TaskManifest;
    let configured: EvalRunConfig = serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": {"kind":"openlab", "overlay":"/unused/overlay", "tasks":["t"]},
        "endpoint_profiles": {"m":{"urls":["http://127.0.0.1:9/v1"], "model":"m", "streaming":true}},
        "agent": {"kind":"native", "preset":"aiperf-shell-v1", "limits":{"model_calls":4},
            "sampling":{"temperature":0.0, "max_output_tokens":64}},
        "sandbox": {}
    }))
    .unwrap();
    configured.validate().unwrap();
    let root = tempfile::tempdir().unwrap();
    let digest =
        aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"direct-openlab");
    let task = BoundHarborTask::synthetic(
        TaskManifest {
            name: "t".into(),
            ordinal: 0,
            dataset_name: "openlab".into(),
            lock_sha256: "1".repeat(64),
            selection_sha256: "2".repeat(64),
            harbor_sha256: "3".repeat(64),
            source_digest: digest.clone(),
            normalized_package_digest: digest,
            workdir: "/workspace".into(),
            user: None,
            verifier_user: None,
            environment: Default::default(),
            verifier_environment: Default::default(),
            resources: None,
            agent_network: PhaseNetwork::NoNetwork,
            verifier_network: PhaseNetwork::NoNetwork,
            agent_timeout: None,
            verifier_timeout: None,
        },
        "must not execute",
        root,
    );
    let output = tempfile::tempdir().unwrap();
    let error = run_task(
        &configured,
        &task,
        output.path(),
        &LocalProvider::docker_task_source(),
        &RunCancellation::new(),
    )
    .await
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("dataset.kind: openlab runs through the eval scheduler"),
        "{error:#}"
    );
    assert_eq!(std::fs::read_dir(output.path()).unwrap().count(), 0);
}

/// End-to-end through `run_task` with the fake container provider: an
/// authored two-step task whose steps carry `workdir/` overlays with
/// setup.sh scripts runs every step's Harbor prepare order (overlay
/// upload, setup.sh, healthcheck), persists each step, and aggregates the
/// per-step rewards.
#[test]
fn multi_step_program_runs_step_setup_and_aggregates_rewards() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = 1.0",
        first_reward_matches: true,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: None,
        expected_steps: 2,
        expected_reward: Some(0.5),
    });
}

#[test]
fn multi_step_program_empty_min_reward_map_continues_after_zero_reward() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: false,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: None,
        expected_steps: 2,
        expected_reward: Some(0.0),
    });
}

#[test]
fn multi_step_program_empty_min_reward_table_continues_after_zero_reward() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "[steps.min_reward]",
        first_reward_matches: false,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: None,
        expected_steps: 2,
        expected_reward: Some(0.0),
    });
}

#[test]
fn multi_step_program_nonempty_min_reward_map_stops_after_same_zero_reward() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = { reward = 1.0 }",
        first_reward_matches: false,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: None,
        expected_steps: 1,
        expected_reward: Some(0.0),
    });
}

#[test]
fn multi_step_program_empty_min_reward_map_does_not_mask_first_verifier_fault() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: true,
        first_verifier_fault: true,
        final_reward_matches: false,
        later_verifier_fault: None,
        expected_steps: 1,
        expected_reward: None,
    });
}

#[derive(Clone, Copy)]
struct MultiStepGateCase {
    is_explicit_single_step: bool,
    reward_strategy: &'static str,
    agent_control: NativeAgentControl,
    first_gate_declaration: &'static str,
    first_reward_matches: bool,
    first_verifier_fault: bool,
    final_reward_matches: bool,
    later_verifier_fault: Option<aiperf_eval::runs::trial::fake::FakeOperation>,
    expected_steps: usize,
    expected_reward: Option<f64>,
}

fn run_multi_step_gate_control(case: MultiStepGateCase) {
    run_multi_step_gate_control_with_cancellation(case, None);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExplicitOneStepCancellation {
    BeforeVerification,
    AfterVerification,
}

fn run_multi_step_gate_control_with_cancellation(
    case: MultiStepGateCase,
    cancellation_point: Option<ExplicitOneStepCancellation>,
) {
    // The trial program's stage futures are large; run the drive on a
    // dedicated big-stack thread like the binary's main-thread budget.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeFault, FakeOperation, FakeScript};
    use serde_json::json;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

            let state = FakeContainerState::new(FakeScript {
                faults: if case.first_verifier_fault {
                    vec![FakeFault { task: "steps".into(), op: FakeOperation::Verifier, times: 1 }]
                } else { Vec::new() },
                ..FakeScript::default()
            });
            let verifier_started = matches!(
                cancellation_point,
                Some(ExplicitOneStepCancellation::BeforeVerification)
            )
            .then(|| state.block_next_verifier());
            let out = tempfile::tempdir().unwrap();
            let output = out.path().join("run");
            let model_state = state.clone();
            let model_output = output.clone();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let model = tokio::task::spawn_local(async move {
                // Two steps, one agent session each: a bash write tool
                // call, then the shell protocol's two submit confirmations.
                let mut timed_out_request = None;
                for (session, (path, content)) in [
                    ("/work/answer-one.txt", "1"),
                    ("/work/answer-two.txt", "2"),
                ]
                .into_iter()
                .take(case.expected_steps)
                .enumerate()
                {
                    for (index, tool, arguments) in [
                        (0, "bash", format!(r#"{{"command":"write {path} {content}"}}"#)),
                        (1, "submit", "{}".to_owned()),
                        (2, "submit", "{}".to_owned()),
                    ].into_iter().take(match case.agent_control {
                        NativeAgentControl::Submit | NativeAgentControl::RootPublicationCollision | NativeAgentControl::WitnessPublicationCollision => 3,
                        NativeAgentControl::ModelBudget => 1,
                        NativeAgentControl::ContentFilter => 2,
                        NativeAgentControl::FirstWallTimeout if session == 0 => 2,
                        NativeAgentControl::FirstWallTimeout => 3,
                    }) {
                        let (mut stream, _) = listener.accept().await.unwrap();
                        let mut head = Vec::new();
                        while !head.ends_with(b"\r\n\r\n") {
                            assert!(head.len() < 64 * 1024);
                            head.push(stream.read_u8().await.unwrap());
                        }
                        let head = String::from_utf8(head).unwrap();
                        let length = head
                            .lines()
                            .filter_map(|line| line.split_once(':'))
                            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                            .unwrap()
                            .1
                            .trim()
                            .parse::<usize>()
                            .unwrap();
                        let mut body = vec![0; length];
                        stream.read_exact(&mut body).await.unwrap();
                        #[cfg(unix)]
                        if case.agent_control == NativeAgentControl::WitnessPublicationCollision && session == 1 && index == 2 {
                            let original = aiperf_core::fsio::artifact_file::open_directory_no_follow(
                                &model_output.join("trials/m/steps/rep-0/trial-0")
                            ).unwrap();
                            aiperf_core::fsio::artifact_file::create_private_directory_at(&original, "verify-1").unwrap();
                        }
                        #[cfg(unix)]
                        if case.agent_control == NativeAgentControl::RootPublicationCollision && session == 1 && index == 2 {
                            let original = aiperf_core::fsio::artifact_file::open_directory_no_follow(
                                &model_output.join("trials/m/steps/rep-0/trial-0")
                            ).unwrap();
                            aiperf_core::fsio::artifact_file::write_create_new_at(&original, "trial.json", b"occupied-by-fixture\n").unwrap();
                        }
                        if case.agent_control == NativeAgentControl::FirstWallTimeout && session == 0 && index == 1 {
                            // The first Session's real second HTTP call stays
                            // unanswered until its own Runner wall abort
                            // closes it. The successor must still call us.
                            timed_out_request = Some(tokio::task::spawn_local(async move {
                                let mut after_body = Vec::new();
                                stream.read_to_end(&mut after_body).await.unwrap();
                                assert!(after_body.is_empty());
                            }));
                            continue;
                        }
                        if session == 1 && index == 0
                            && let Some(operation) = case.later_verifier_fault
                        {
                            use crate::model::wire::journal::EvalJournalEvent;
                            let journal = aiperf_eval::runs::journal::read_journal(
                                &model_output.join("journal.jsonl")
                            ).unwrap();
                            let closed = journal.iter().filter_map(|record| match &record.event {
                                EvalJournalEvent::StepClosed { closure } => Some(closure),
                                _ => None,
                            }).collect::<Vec<_>>();
                            assert_eq!(closed.len(), 1, "arm only after the ORIGINAL first closure ACK");
                            assert_eq!(closed[0].step.ordinal, 0);
                            assert_eq!(closed[0].reward, Some(1.0));
                            let path = model_output.join(closed[0].record.as_str());
                            let original: crate::model::wire::step::result::StepVerificationWitness =
                                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                            assert_eq!(original.step, closed[0].step);
                            assert!(matches!(&original.verification,
                                crate::model::wire::trial::record::VerifyRecord::Verified { metrics, .. }
                                if metrics.get("reward") == Some(&1.0)));
                            use aiperf_workloads::agent::blobs::BlobResolver as _;
                            let sealed = aiperf_workloads::agent::blobs::FileBlobResolver::open(path.parent().unwrap()).unwrap()
                                .resolve(&original.report.unwrap()).unwrap();
                            assert_eq!(serde_json::from_slice::<Value>(&sealed).unwrap(),
                                serde_json::to_value(&original.verification).unwrap());
                            model_state.arm_fault(FakeFault { task: "steps".into(), op: operation, times: 1 });
                        }
                        let mut call = json!({
                            "id": format!("completion-{session}-{index}"),
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": "m",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": format!("call-{session}-{index}"),
                                        "type": "function",
                                        "function": {"name": tool, "arguments": arguments}
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        let mut terminal = json!({
                            "id": format!("completion-{session}-{index}"),
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": "m",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                        });
                        if case.agent_control == NativeAgentControl::ContentFilter && index == 1 {
                            call["choices"][0]["delta"] = json!({"role":"assistant", "content":"Request refused."});
                            terminal["choices"][0]["finish_reason"] = json!("content_filter");
                        }
                        let response =
                            format!("data: {call}\n\ndata: {terminal}\n\ndata: [DONE]\n\n")
                                .into_bytes();
                        let header = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", response.len());
                        stream.write_all(header.as_bytes()).await.unwrap();
                        stream.write_all(&response).await.unwrap();
                        stream.shutdown().await.unwrap();
                    }
                }
                if let Some(request) = timed_out_request { request.await.unwrap(); }
            });
            let task_root = tempfile::tempdir().unwrap();
            let root = task_root.path();
            std::fs::create_dir(root.join("environment")).unwrap();
            std::fs::write(root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
            std::fs::write(
                root.join("task.toml"),
                "schema_version = \"1.0\"\nmulti_step_reward_strategy = \"mean\"\n[task]\nname = \"example/steps\"\n[environment]\nworkdir = \"/work\"\n[[steps]]\nname = \"one\"\nmin_reward = 1.0\n[steps.healthcheck]\ncommand = \"test -f /work/setup-one.txt\"\n[[steps]]\nname = \"two\"\n[steps.healthcheck]\ncommand = \"test -f /work/setup-two.txt\"\n".replace("min_reward = 1.0", case.first_gate_declaration)
                    .replace("multi_step_reward_strategy = \"mean\"", &format!("multi_step_reward_strategy = {:?}", case.reward_strategy))
                    .replace("[steps.healthcheck]\ncommand = \"test -f /work/setup-one.txt\"", if case.agent_control == NativeAgentControl::FirstWallTimeout {
                        // The mock withholds the SECOND model response, so
                        // startup and the first bash call must finish before
                        // this wall expires. A subsecond wall races that
                        // sequence on loaded debug builds. Fractional timeout
                        // admission is covered by importer boundary tests.
                        "[steps.agent]\ntimeout_sec = 10\n[steps.healthcheck]\ncommand = \"test -f /work/setup-one.txt\""
                    } else { "[steps.healthcheck]\ncommand = \"test -f /work/setup-one.txt\"" })
                    .replacen("\n[[steps]]\nname = \"two\"\n[steps.healthcheck]\ncommand = \"test -f /work/setup-two.txt\"\n", "", if case.is_explicit_single_step { 1 } else { 0 })
                    + if case.later_verifier_fault.is_some() { "[[steps]]\nname = \"three\"\n" } else { "" },
            )
            .unwrap();
            std::fs::write(
                root.join("environment/fake-image.json"),
                br#"{"task":"steps","workdir":"/work","files":{}}"#,
            )
            .unwrap();
            std::fs::create_dir_all(root.join("steps/one/workdir")).unwrap();
            std::fs::write(root.join("steps/one/instruction.md"), "First step.\n").unwrap();
            std::fs::write(
                root.join("steps/one/workdir/setup.sh"),
                "write /work/setup-one.txt ready\n",
            )
            .unwrap();
            std::fs::create_dir_all(root.join("steps/one/tests")).unwrap();
            std::fs::write(root.join("steps/one/tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(
                root.join("steps/one/tests/fake-expect.json"),
                if case.first_reward_matches {
                    br#"{"/work/setup-one.txt":"ready","/work/answer-one.txt":"1"}"# as &[u8]
                } else {
                    br#"{"/work/setup-one.txt":"ready","/work/answer-one.txt":"wrong"}"# as &[u8]
                },
            )
            .unwrap();
            std::fs::create_dir_all(root.join("steps/two/workdir")).unwrap();
            std::fs::write(root.join("steps/two/instruction.md"), "Second step.\n").unwrap();
            std::fs::write(
                root.join("steps/two/workdir/setup.sh"),
                "write /work/setup-two.txt ready\n",
            )
            .unwrap();
            std::fs::create_dir_all(root.join("steps/two/tests")).unwrap();
            std::fs::write(root.join("steps/two/tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(
                root.join("steps/two/tests/fake-expect.json"),
                if case.final_reward_matches {
                    br#"{"/work/setup-two.txt":"ready","/work/answer-two.txt":"2"}"# as &[u8]
                } else {
                    br#"{"/work/setup-two.txt":"ready","/work/answer-two.txt":"mismatch"}"# as &[u8]
                },
            )
            .unwrap();
            if case.later_verifier_fault.is_some() {
                std::fs::create_dir_all(root.join("steps/three/tests")).unwrap();
                std::fs::write(root.join("steps/three/instruction.md"), "This successor must not run.\n").unwrap();
                std::fs::write(root.join("steps/three/tests/test.sh"), "#!/bin/sh\n").unwrap();
            }
            let imported = crate::source::import::HarborImporter::new(
                &crate::source::import::NativeSourceAcquirer,
            )
            .import(&crate::source::import::HarborSource::local(root.to_string_lossy()).unwrap())
            .unwrap();
            let task = aiperf_eval::execution::task::harbor::BoundHarborTask::bind_package_program(
                &imported,
                "steps",
                None,
            )
            .unwrap();
            let configured: EvalRunConfig = serde_json::from_value(json!({
                "schema": "aiperf.eval/1",
                "dataset": {
                    "kind": "harbor",
                    "lock": "/unused/lock.json",
                    "tasks": ["steps"],
                    "visibility": "public",
                    "max_source_bytes": 1048576,
                    "max_source_entries": 1000
                },
                "endpoint_profiles": {"m": {
                    "urls": [format!("http://{address}/v1")],
                    "model": "m",
                    "streaming": true
                }},
                "agent": {
                    "kind": "native",
                    "preset": "aiperf-shell-v1",
                    "limits": {"model_calls": 8, "wall_time_seconds": 60.0},
                    "sampling": {"temperature": 0.0, "max_output_tokens": 128}
                },
                "sandbox": {"verify": "in_place"},
                "capture": {"raw": true}
            }))
            .unwrap();
            let mut configured = configured;
            if case.agent_control == NativeAgentControl::ModelBudget {
                configured.agent.limits.model_calls = Some(1);
            }
            if case.agent_control == NativeAgentControl::FirstWallTimeout {
                // Use original per-step authored allowances, not a short
                // configured override that also races the healthy successor.
                configured.agent.limits.wall_time_seconds = None;
            }
            let task = super::custody::prepare_program(&configured, task);
            if case.agent_control == NativeAgentControl::FirstWallTimeout {
                let bindings = task.prepared_program().unwrap().bindings();
                assert_eq!(bindings[0].manifest.agent_timeout, Some(std::time::Duration::from_secs(10)));
                assert_ne!(bindings[1].manifest.agent_timeout, bindings[0].manifest.agent_timeout);
            }
            if case.is_explicit_single_step {
                assert!(task.prepared_program().is_none(), "ingress preserves its actual prepared singleton");
                assert_eq!(task.imported().unwrap().package.live_execution_plan().unwrap().steps().len(), 1);
            }
            let provider = LocalProvider::Fake(state.clone());
            let cancellation = RunCancellation::new();
            if matches!(
                cancellation_point,
                Some(ExplicitOneStepCancellation::AfterVerification)
            ) {
                aiperf_eval::runs::run::cancel_trial_before_worker_drain_once();
            }
            let summary = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                async {
                    let mut execution = Box::pin(run_task(
                        &configured,
                        &task,
                        &output,
                        &provider,
                        &cancellation,
                    ));
                    if let Some(started) = verifier_started {
                        tokio::select! {
                            result = &mut execution => match result {
                                Ok(summary) => panic!("run completed before verifier entry: {summary:?}"),
                                Err(error) => panic!("run ended before verifier entry: {error:#}"),
                            },
                            started = started => started.unwrap(),
                        }
                        cancellation.cancel();
                    }
                    execution.await
                },
            )
            .await
            .expect("the multi-step run must settle");
            tokio::time::timeout(std::time::Duration::from_secs(30), model)
                .await
                .expect("the expected original step sessions must all reach the model server")
                .unwrap();
            if case.agent_control == NativeAgentControl::RootPublicationCollision {
                use crate::model::wire::journal::EvalJournalEvent;
                assert!(summary.is_err(), "an unpublishable root cannot report completion");
                assert_eq!(state.live_containers(), 0);
                let trial = output.join("trials/m/steps/rep-0/trial-0");
                assert_eq!(std::fs::read(trial.join("trial.json")).unwrap(), b"occupied-by-fixture\n");
                let journal = aiperf_eval::runs::journal::read_journal(&output.join("journal.jsonl")).unwrap();
                assert_eq!(journal.iter().filter(|record| matches!(&record.event, EvalJournalEvent::StepClosed { closure } if closure.reward == Some(1.0))).count(), 2,
                    "both genuine independent grades precede the root publication failure");
                assert!(journal.iter().all(|record| !matches!(&record.event,
                    EvalJournalEvent::TrialFinished { .. } | EvalJournalEvent::Closed { .. })));
                return;
            }
            let summary = summary.unwrap();
            assert_eq!(state.live_containers(), 0);
            let trial_dir = output.join("trials/m/steps/rep-0/trial-0");
            let document: Value =
                serde_json::from_slice(&std::fs::read(trial_dir.join("trial.json")).unwrap())
                    .unwrap();
            if let Some(point) = cancellation_point {
                use crate::model::wire::trial::record::VerifyRecord;

                assert_eq!(summary.reward, None);
                assert!(matches!(
                    summary.verification.as_ref(),
                    Some(VerifyRecord::NotRun {})
                ));
                assert_eq!(document["verification"], json!({"kind":"not_run"}));
                assert!(document["reward"].is_null());
                assert_eq!(document["program_interrupted"], true);
                assert_eq!(document["completion"], json!({
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted",
                }));
                assert_eq!(
                    serde_json::to_value(summary.completion.as_ref()).unwrap(),
                    document["completion"]
                );
                match point {
                    ExplicitOneStepCancellation::BeforeVerification => {
                        assert!(!trial_dir.join("verify-0").exists());
                        assert!(document.get("program_reference").is_none());
                        assert!(!state.log().iter().any(|entry| entry == "verify:steps"));
                    }
                    ExplicitOneStepCancellation::AfterVerification => {
                        let original: crate::model::wire::step::result::StepVerificationWitness =
                            serde_json::from_slice(&std::fs::read(
                                trial_dir.join("verify-0/verification.json"),
                            ).unwrap()).unwrap();
                        assert!(matches!(
                            &original.verification,
                            VerifyRecord::Verified { metrics, .. }
                                if metrics.get("reward") == Some(&1.0)
                        ));
                        assert!(document["program_reference"].is_object());
                        assert_eq!(document["steps"].as_array().unwrap().len(), 1);
                    }
                }
                let run = aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap();
                let repetition = &run.profiles["m"].tasks[0].repetitions[0];
                assert_eq!(
                    repetition.classification,
                    crate::model::report::classification::TrialClassification::Excluded {
                        reason: crate::model::report::classification::ExclusionReason::Cancelled,
                    }
                );
                assert_eq!(repetition.reward, None);
                aiperf_eval::runs::reporting::write_report(&output).unwrap();
                let report: Value = serde_json::from_slice(
                    &std::fs::read(output.join("report.json")).unwrap(),
                ).unwrap();
                assert_eq!(report["profiles"]["m"]["complete"], false);
                assert_eq!(report["profiles"]["m"]["completion"], "incomplete");
                assert_eq!(report["profiles"]["m"]["excluded"], 1);
                assert_eq!(report["profiles"]["m"]["unscored"], 0);
                assert_eq!(report["profiles"]["m"]["passed"], 0);
                return;
            }
            assert_eq!(summary.reward, case.expected_reward);
            assert_eq!(document["reward"], json!(case.expected_reward));
            if case.is_explicit_single_step {
                assert_eq!(document["completion"], json!({
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "completed",
                }));
                aiperf_eval::runs::reporting::write_report(&output).unwrap();
                let report: Value = serde_json::from_slice(
                    &std::fs::read(output.join("report.json")).unwrap(),
                ).unwrap();
                assert_eq!(report["profiles"]["m"]["complete"], true);
                assert_eq!(report["profiles"]["m"]["completion"], "complete");
                assert_eq!(report["profiles"]["m"]["passed"], 1);
                // The same writer-produced verified shape without the
                // completion marker still proves completion without losing its score.
                let mut without_marker = document.clone();
                without_marker.as_object_mut().unwrap().remove("completion");
                std::fs::write(trial_dir.join("trial.json"), serde_json::to_vec(&without_marker).unwrap()).unwrap();
                aiperf_eval::runs::reporting::write_report(&output).unwrap();
                let historical_report: Value = serde_json::from_slice(
                    &std::fs::read(output.join("report.json")).unwrap(),
                ).unwrap();
                assert_eq!(historical_report, report);
                std::fs::write(trial_dir.join("trial.json"), serde_json::to_vec(&document).unwrap()).unwrap();
            }
            if !case.is_explicit_single_step {
                assert!(
                    document.get("completion").is_none(),
                    "true multi-step programs prove completion through the parent reference"
                );
            }
            if case.expected_reward == Some(1.0) {
                use crate::model::wire::journal::EvalJournalEvent;
                let journal_path = output.join("journal.jsonl");
                let original = std::fs::read(&journal_path).unwrap();
                let mut records = aiperf_eval::runs::journal::read_journal(&journal_path).unwrap();
                assert!(matches!(records.last().unwrap().event, EvalJournalEvent::Closed { complete: true }));
                assert_eq!(aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap().journal_complete, Some(true));
                let encode = |records: &[aiperf_eval::runs::journal::EvalJournalRecord]| {
                    records.iter().flat_map(|record| {
                        let mut bytes = serde_json::to_vec(record).unwrap();
                        bytes.push(b'\n');
                        bytes
                    }).collect::<Vec<_>>()
                };
                records.last_mut().unwrap().event = EvalJournalEvent::Closed { complete: false };
                std::fs::write(&journal_path, encode(&records)).unwrap();
                aiperf_eval::runs::reporting::write_report(&output).unwrap();
                let report: Value = serde_json::from_slice(
                    &std::fs::read(output.join("report.json")).unwrap(),
                ).unwrap();
                assert_eq!(report["profiles"]["m"]["complete"], false);
                assert_eq!(report["profiles"]["m"]["infrastructure_failed"], 0);
                assert_eq!(report["profiles"]["m"]["harness_faults"], 0);
                // The writer's durable trial remains, but its final journal
                // close is missing/torn, as in the real publication crash gap.
                records.pop();
                let mut prefix = encode(&records);
                std::fs::write(&journal_path, &prefix).unwrap();
                assert_eq!(aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap().journal_complete, Some(false));
                prefix.extend_from_slice(b"{\"seq\":");
                std::fs::write(&journal_path, prefix).unwrap();
                // A newline-less tail is not an unclosed journal: the program
                // route's final trial read uses the strict journal reader and
                // refuses it as Corrupt.
                assert!(matches!(
                    aiperf_eval::runs::reporting::reader::read_run_dir(&output),
                    Err(aiperf_eval::runs::reporting::ReportError::Corrupt { .. })
                ));
                std::fs::write(&journal_path, original).unwrap();
            }
            assert_eq!(document["verification"], serde_json::to_value(summary.verification.as_ref().unwrap()).unwrap());
            let harbor = aiperf_eval::runs::export::harbor::export_harbor(&output, None).unwrap();
            let trial: Value = serde_json::from_slice(&std::fs::read(
                harbor.output_path.join("m/steps__rep-0/result.json")
            ).unwrap()).unwrap();
            assert_eq!(trial["verifier_result"]["rewards"]["reward"], json!(case.expected_reward));
            if case.expected_reward.is_some() { assert!(trial["exception_info"].is_null()); }
            else { assert!(trial["verifier_result"].is_null()); assert!(!trial["exception_info"].is_null()); }
            if case.agent_control == NativeAgentControl::WitnessPublicationCollision {
                assert_eq!(document["verification"]["kind"], "verified");
                assert_eq!(document["verification"]["metrics"]["reward"], 1.0);
                assert_eq!(document["program_failure"]["kind"], "publication");
                assert_eq!(document["program_failure"]["step"]["ordinal"], 1);
                assert!(!document["program_failure"]["reason"].as_str().unwrap().is_empty());
                let reference: crate::model::wire::step::result::ProgramAggregateReference = serde_json::from_value(document["program_reference"].clone()).unwrap();
                let parent: Value = serde_json::from_slice(&std::fs::read(output.join(reference.record.as_str())).unwrap()).unwrap();
                assert_eq!(parent["program_failure"], document["program_failure"]);
                assert_eq!(parent["closing_step_ordinal"], 1);
                assert_eq!(parent["program"]["steps"].as_array().unwrap().len(), 1);
                assert!(parent["program"]["reward"].is_null());
                assert_eq!(parent["program"]["diagnostic_reward"]["metrics"]["reward"], 1.0);
                assert!(!trial_dir.join("verify-1/verification.json").exists());
            } else if let Some(operation) = case.later_verifier_fault {
                use crate::model::wire::trial::record::NoRewardCause;
                use crate::model::wire::trial::record::VerifyRecord;
                use crate::model::wire::trial::stage::TrialStage;
                use crate::model::wire::journal::EvalJournalEvent;
                match (operation, summary.verification.as_ref().unwrap()) {
                    (FakeOperation::Verifier, VerifyRecord::Failed(failure)) => assert_eq!(failure.stage, TrialStage::Verify),
                    (FakeOperation::VerifierNoReward, VerifyRecord::NoReward { cause: NoRewardCause::RewardAbsent, exit_status: Some(0) })
                    | (FakeOperation::VerifierInvalidReward, VerifyRecord::NoReward { cause: NoRewardCause::RewardInvalid, exit_status: Some(0) }) => {},
                    other => panic!("original later verifier disposition changed: {other:?}"),
                }
                assert!(document["verification"].get("metrics").is_none());
                let reference: crate::model::wire::step::result::ProgramAggregateReference = serde_json::from_value(document["program_reference"].clone()).unwrap();
                let bytes = std::fs::read(output.join(reference.record.as_str())).unwrap();
                assert_eq!(reference.sha256, format!("{:x}", sha2::Sha256::digest(&bytes)));
                let parent: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(parent["generation"], 3);
                assert_eq!(parent["program"]["settled"], false);
                assert!(parent["program"]["reward"].is_null());
                if case.reward_strategy == "mean" {
                    assert_eq!(parent["program"]["diagnostic_reward"]["metrics"]["reward"], 1.0);
                } else {
                    assert!(parent["program"]["diagnostic_reward"].is_null(), "Final cannot fall back to a prior Mean diagnostic");
                }
                assert_eq!(parent["program"]["strategy"], case.reward_strategy);
                let journal = aiperf_eval::runs::journal::read_journal(&output.join("journal.jsonl")).unwrap();
                let closed = journal.iter().filter_map(|record| match &record.event {
                    EvalJournalEvent::StepClosed { closure } => Some(closure), _ => None,
                }).collect::<Vec<_>>();
                assert_eq!(closed.len(), if operation == FakeOperation::Verifier { 1 } else { 2 });
                assert_eq!(closed[0].reward, Some(1.0));
                assert_eq!(parent["program"]["steps"].as_array().unwrap().len(), closed.len());
                if operation == FakeOperation::Verifier {
                    assert!(!trial_dir.join("verify-1/verification.json").exists(), "hard failure cannot invent a later witness");
                } else {
                    assert_eq!(closed[1].reward, None);
                    let later: crate::model::wire::step::result::StepVerificationWitness = serde_json::from_slice(
                        &std::fs::read(output.join(closed[1].record.as_str())).unwrap()).unwrap();
                    assert_eq!(document["verification"], serde_json::to_value(&later.verification).unwrap());
                }
                assert!(!trial_dir.join("steps/three").exists(), "later failure cannot admit the authored successor");
                assert!(!trial_dir.join("verify-2").exists());
                assert!(journal.iter().any(|record| matches!(record.event,
                    EvalJournalEvent::TrialFinished { reward: None, classification, .. }
                    if !matches!(classification, crate::model::report::classification::TrialClassification::Scored { .. }))));
            } else if case.first_verifier_fault {
                use crate::model::wire::trial::record::VerifyRecord;
                use crate::model::wire::trial::stage::TrialStage;
                assert!(matches!(&summary.verification, Some(VerifyRecord::Failed(failure))
                    if failure.stage == TrialStage::Verify));
                assert_eq!(document["verification"]["kind"], "failed");
                assert_eq!(document["verification"]["stage"], "verify");
                assert!(document["verification"].get("metrics").is_none());
                assert!(document["steps"].as_array().is_none_or(Vec::is_empty),
                    "a real first verifier fault must not fabricate a completed grade");
            } else {
                assert_eq!(document["verification"]["kind"], "verified");
                assert_eq!(document["verification"]["metrics"]["reward"], json!(if (case.expected_steps == 2 && case.final_reward_matches) || (case.expected_steps == 1 && case.first_reward_matches) { 1.0 } else { 0.0 }));
                let original: crate::model::wire::step::result::StepVerificationWitness = serde_json::from_slice(
                    &std::fs::read(trial_dir.join(format!("verify-{}/verification.json", case.expected_steps - 1))).unwrap(),
                ).unwrap();
                assert_eq!(document["verification"], serde_json::to_value(&original.verification).unwrap());
                use aiperf_workloads::agent::blobs::BlobResolver as _;
                let sealed = aiperf_workloads::agent::blobs::FileBlobResolver::open(&trial_dir.join(format!("verify-{}", case.expected_steps - 1))).unwrap()
                    .resolve(&original.report.unwrap()).unwrap();
                assert_eq!(document["verification"], serde_json::from_slice::<Value>(&sealed).unwrap());
                let reference: crate::model::wire::step::result::ProgramAggregateReference = serde_json::from_value(document["program_reference"].clone()).unwrap();
                reference.validate().unwrap();
                let parent_bytes = std::fs::read(output.join(reference.record.as_str())).unwrap();
                assert_eq!(reference.sha256, format!("{:x}", sha2::Sha256::digest(&parent_bytes)));
                let parent: Value = serde_json::from_slice(&parent_bytes).unwrap();
                assert_eq!(parent["program"]["reward"]["metrics"]["reward"], json!(case.expected_reward));
                assert!(parent["program"]["diagnostic_reward"].is_null());
                if case.is_explicit_single_step {
                    assert_eq!(parent["generation"], 1);
                    assert_eq!(parent["program"]["required_steps"], 1);
                    assert_eq!(parent["program"]["steps"].as_array().unwrap().len(), 1);
                    assert_eq!(parent["program"]["strategy"], "final");
                }
                if case.agent_control != NativeAgentControl::Submit {
                    use aiperf_core::model::agent::limits::AgentLimitKind;
                    use aiperf_core::model::agent::stop::AgentStopReason;
                    use aiperf_core::model::agent::stop::ProviderFailureClass;
                    use aiperf_core::model::agent::trajectory::TrajectoryEvent;
                    use aiperf_core::model::agent::trajectory::TrajectoryRecord;
                    let expected_stop = match case.agent_control {
                        NativeAgentControl::ModelBudget => AgentStopReason::Limit { limit: AgentLimitKind::ModelCalls },
                        NativeAgentControl::ContentFilter => AgentStopReason::ProviderFailed { class: ProviderFailureClass::Refused },
                        NativeAgentControl::FirstWallTimeout => AgentStopReason::Submitted,
                        NativeAgentControl::Submit | NativeAgentControl::RootPublicationCollision | NativeAgentControl::WitnessPublicationCollision => unreachable!(),
                    };
                    assert_eq!(summary.stop, Some(expected_stop));
                    for ordinal in 0..2 {
                        let witness: crate::model::wire::step::result::StepVerificationWitness = serde_json::from_slice(
                            &std::fs::read(trial_dir.join(format!("verify-{ordinal}/verification.json"))).unwrap()
                        ).unwrap();
                        let agent = witness.agent.as_ref().unwrap();
                        let step_stop = if case.agent_control == NativeAgentControl::FirstWallTimeout && ordinal == 0 {
                            AgentStopReason::Limit { limit: AgentLimitKind::WallTime }
                        } else { expected_stop };
                        assert_eq!(agent.stop, step_stop);
                        assert_eq!(agent.counters.model_calls, match case.agent_control {
                            NativeAgentControl::ModelBudget => 1,
                            NativeAgentControl::FirstWallTimeout if ordinal == 1 => 3,
                            _ => 2,
                        });
                        if case.agent_control != NativeAgentControl::FirstWallTimeout || ordinal == 0 {
                            assert_eq!(agent.counters.tool_calls, 1, "the actual bash dispatcher completed, not a synthetic grade");
                        }
                        assert!(matches!(&witness.verification, crate::model::wire::trial::record::VerifyRecord::Verified { metrics, .. }
                            if metrics.get("reward") == Some(&1.0)));
                        let session = if ordinal == 0 { trial_dir.join("steps/one") } else { trial_dir.clone() };
                        let bytes = std::fs::read(session.join("trajectory.jsonl")).unwrap();
                        assert_eq!(agent.trajectory.as_ref().unwrap().sha256, format!("{:x}", sha2::Sha256::digest(&bytes)));
                        let trajectory = bytes.split(|byte| *byte == b'\n').filter(|line| !line.is_empty()).map(|line|
                            serde_json::from_slice::<TrajectoryRecord>(line).unwrap()).collect::<Vec<_>>();
                        assert!(trajectory.iter().any(|record| matches!(&record.event,
                            TrajectoryEvent::ToolCallCompleted(tool) if matches!(tool.termination, aiperf_core::model::agent::tool::ToolTermination::Exited { code: 0 }))));
                        assert!(trajectory.iter().any(|record| matches!(&record.event,
                            TrajectoryEvent::Stopped(stop) if stop.stop == step_stop && stop.counters == agent.counters)));
                    }
                }
                let steps = document["steps"].as_array().unwrap();
                assert_eq!(steps.len(), case.expected_steps);
                assert_eq!(steps[0]["name"], "one");
                assert_eq!(steps[0]["reward"], json!(if case.first_reward_matches { 1.0 } else { 0.0 }));
                let step_one: Value = serde_json::from_slice(
                    &std::fs::read(trial_dir.join("steps/one/trial.json")).unwrap(),
                ).unwrap();
                assert_eq!(step_one["reward"], steps[0]["reward"]);
                if case.expected_steps == 2 {
                    assert_eq!(steps[1]["name"], "two");
                    assert_eq!(steps[1]["reward"], json!(if case.final_reward_matches { 1.0 } else { 0.0 }));
                    let step_two: Value = serde_json::from_slice(
                        &std::fs::read(trial_dir.join("steps/two/trial.json")).unwrap(),
                    ).unwrap();
                    assert_eq!(step_two["reward"], json!(if case.final_reward_matches { 1.0 } else { 0.0 }));
                    assert!(trial_dir.join("steps/two/agent-stage.json").is_file());
                }
            }
            assert!(trial_dir.join("steps/one/agent-stage.json").is_file());
            if case.expected_steps == 1 {
                assert!(!trial_dir.join("steps/two").exists(), "no successor may prepare or run");
            }
            // Prepare ordering: each step's setup.sh ran before its agent
            // session, and each step's healthcheck observed the effect.
            let log = state.log();
            let step_setups: Vec<usize> = log
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.as_str() == "step-setup:steps")
                .map(|(index, _)| index)
                .collect();
            let agent_runs: Vec<usize> = log
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.as_str() == "agent:steps")
                .map(|(index, _)| index)
                .collect();
            let healthchecks: Vec<usize> = log
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.starts_with("step-health:steps:"))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(step_setups.len(), case.expected_steps, "{log:?}");
            assert_eq!(healthchecks.len(), case.expected_steps, "{log:?}");
            assert_eq!(log.iter().filter(|entry| entry.as_str() == "verify:steps").count(), case.expected_steps, "{log:?}");
            assert!(
                step_setups[0] < healthchecks[0] && healthchecks[0] < agent_runs[0],
                "{log:?}"
            );
            if case.expected_steps == 2 {
                assert!(step_setups[1] < healthchecks[1]
                    && healthchecks[1] < *agent_runs.last().unwrap(), "{log:?}");
            }
            // The completed program's trajectory resolves through the
            // singleton trial root on export.
            if !case.first_verifier_fault {
                let export = aiperf_eval::runs::export::atif::export_atif(&output, None);
                assert!(export.is_ok(), "export failed: {:?}", export.err());
            }
        });
    })
    .unwrap()
    .join()
    .unwrap();
}

/// An unmet `min_reward` gate ends the program after the gated step
/// without running the successor, exactly like pinned Harbor's
/// `_should_stop_after_step`: the trial completes with the aggregate of
/// its completed steps.
#[test]
fn multi_step_program_stops_after_an_unmet_min_reward_gate() {
    // The trial program's stage futures are large; run the drive on a
    // dedicated big-stack thread like the binary's main-thread budget.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
    use serde_json::json;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let model = tokio::task::spawn_local(async move {
                // Only the first step's session runs: write, submit, submit.
                for index in 0..3 {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut head = Vec::new();
                    while !head.ends_with(b"\r\n\r\n") {
                        assert!(head.len() < 64 * 1024);
                        head.push(stream.read_u8().await.unwrap());
                    }
                    let head = String::from_utf8(head).unwrap();
                    let length = head
                        .lines()
                        .filter_map(|line| line.split_once(':'))
                        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                        .unwrap()
                        .1
                        .trim()
                        .parse::<usize>()
                        .unwrap();
                    let mut body = vec![0; length];
                    stream.read_exact(&mut body).await.unwrap();
                    let (tool, arguments) = if index == 0 {
                        ("bash", r#"{"command":"write /work/answer-one.txt unexpected"}"#)
                    } else {
                        ("submit", "{}")
                    };
                    let call = json!({
                        "id": format!("completion-{index}"),
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "m",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": format!("call-{index}"),
                                    "type": "function",
                                    "function": {"name": tool, "arguments": arguments}
                                }]
                            },
                            "finish_reason": null
                        }]
                    });
                    let terminal = json!({
                        "id": format!("completion-{index}"),
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "m",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                    });
                    let response =
                        format!("data: {call}\n\ndata: {terminal}\n\ndata: [DONE]\n\n")
                            .into_bytes();
                    let header = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", response.len());
                    stream.write_all(header.as_bytes()).await.unwrap();
                    stream.write_all(&response).await.unwrap();
                    stream.shutdown().await.unwrap();
                }
            });
            let task_root = tempfile::tempdir().unwrap();
            let root = task_root.path();
            std::fs::create_dir(root.join("environment")).unwrap();
            std::fs::write(root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
            std::fs::write(
                root.join("task.toml"),
                "schema_version = \"1.0\"\n[task]\nname = \"example/gated\"\n[environment]\nworkdir = \"/work\"\n[[steps]]\nname = \"one\"\nmin_reward = 1.0\n[[steps]]\nname = \"two\"\n",
            )
            .unwrap();
            std::fs::write(
                root.join("environment/fake-image.json"),
                br#"{"task":"gated","workdir":"/work","files":{}}"#,
            )
            .unwrap();
            std::fs::create_dir_all(root.join("steps/one/tests")).unwrap();
            std::fs::write(root.join("steps/one/instruction.md"), "First step.\n").unwrap();
            std::fs::write(root.join("steps/one/tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(
                root.join("steps/one/tests/fake-expect.json"),
                br#"{"/work/answer-one.txt":"1"}"#,
            )
            .unwrap();
            std::fs::create_dir_all(root.join("steps/two/tests")).unwrap();
            std::fs::write(root.join("steps/two/instruction.md"), "Second step.\n").unwrap();
            std::fs::write(root.join("steps/two/tests/test.sh"), "#!/bin/sh\n").unwrap();
            std::fs::write(
                root.join("steps/two/tests/fake-expect.json"),
                br#"{"/work/answer-two.txt":"2"}"#,
            )
            .unwrap();
            let imported = crate::source::import::HarborImporter::new(
                &crate::source::import::NativeSourceAcquirer,
            )
            .import(&crate::source::import::HarborSource::local(root.to_string_lossy()).unwrap())
            .unwrap();
            let task = aiperf_eval::execution::task::harbor::BoundHarborTask::bind_package_program(
                &imported,
                "gated",
                None,
            )
            .unwrap();
            let configured: EvalRunConfig = serde_json::from_value(json!({
                "schema": "aiperf.eval/1",
                "dataset": {
                    "kind": "harbor",
                    "lock": "/unused/lock.json",
                    "tasks": ["gated"],
                    "max_source_bytes": 1048576,
                    "max_source_entries": 1000
                },
                "endpoint_profiles": {"m": {
                    "urls": [format!("http://{address}/v1")],
                    "model": "m",
                    "streaming": true
                }},
                "agent": {
                    "kind": "native",
                    "preset": "aiperf-shell-v1",
                    "limits": {"model_calls": 8, "wall_time_seconds": 60.0},
                    "sampling": {"temperature": 0.0, "max_output_tokens": 128}
                },
                "sandbox": {"verify": "in_place"},
                "capture": {"raw": true}
            }))
            .unwrap();
            let task = super::custody::prepare_program(&configured, task);
            let state = FakeContainerState::new(FakeScript::default());
            let provider = LocalProvider::Fake(state.clone());
            let out = tempfile::tempdir().unwrap();
            let output = out.path().join("run");
            let cancellation = RunCancellation::new();
            let summary = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                run_task(&configured, &task, &output, &provider, &cancellation),
            )
            .await
            .expect("the gated run must settle")
            .unwrap();
            model.await.unwrap();
            // The gate stopped the program: only step one ran, and the
            // trial reward is its verified (zero) reward.
            assert_eq!(summary.reward, Some(0.0));
            assert_eq!(state.live_containers(), 0);
            let trial = output.join("trials/m/gated/rep-0/trial-0");
            let document: Value =
                serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap())
                    .unwrap();
            assert_eq!(document["reward"], json!(0.0));
            let steps = document["steps"].as_array().unwrap();
            assert_eq!(steps.len(), 1);
            assert_eq!(steps[0]["name"], "one");
            assert!(trial.join("steps/one/trial.json").is_file());
            assert!(!trial.join("steps/two").exists());
            // A gated stop leaves resolvable root evidence: the terminal
            // executed step's trajectory is promoted to the trial root.
            let export = aiperf_eval::runs::export::atif::export_atif(&output, None);
            assert!(export.is_ok(), "export failed: {:?}", export.err());
        });
    })
    .unwrap()
    .join()
    .unwrap();
}

#[test]
fn multi_step_mean_zero_then_one_preserves_final_verifier_and_export_scalar() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: false,
        first_verifier_fault: false,
        final_reward_matches: true,
        later_verifier_fault: None,
        expected_steps: 2,
        expected_reward: Some(0.5),
    });
}

#[test]
fn multi_step_later_verifier_fault_retains_first_mean_only_as_diagnostic() {
    run_later_verifier_control(aiperf_eval::runs::trial::fake::FakeOperation::Verifier);
}

#[test]
fn multi_step_later_missing_reward_retains_first_mean_only_as_diagnostic() {
    run_later_verifier_control(aiperf_eval::runs::trial::fake::FakeOperation::VerifierNoReward);
}

#[test]
fn multi_step_later_invalid_reward_retains_first_mean_only_as_diagnostic() {
    run_later_verifier_control(
        aiperf_eval::runs::trial::fake::FakeOperation::VerifierInvalidReward,
    );
}

fn run_later_verifier_control(operation: aiperf_eval::runs::trial::fake::FakeOperation) {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: true,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: Some(operation),
        expected_steps: 2,
        expected_reward: None,
    });
}

#[test]
fn multi_step_final_missing_last_reward_never_falls_back_to_first_grade() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "final",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: true,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: Some(aiperf_eval::runs::trial::fake::FakeOperation::VerifierNoReward),
        expected_steps: 2,
        expected_reward: None,
    });
}

#[test]
fn multi_step_actual_model_budget_keeps_independent_verifier_grade_eligible() {
    run_native_agent_terminal_control(NativeAgentControl::ModelBudget);
}

#[test]
fn multi_step_actual_content_filter_keeps_independent_verifier_grade_eligible() {
    run_native_agent_terminal_control(NativeAgentControl::ContentFilter);
}

#[test]
#[ignore = "real-clock proof: make test-eval-native-timeout-serial"]
fn multi_step_actual_wall_timeout_grade_does_not_cancel_successful_successor() {
    run_native_agent_terminal_control(NativeAgentControl::FirstWallTimeout);
}

#[cfg(unix)]
#[test]
fn native_root_attempt_publication_failure_cannot_finish_program_journal() {
    run_native_agent_terminal_control(NativeAgentControl::RootPublicationCollision);
}

#[cfg(unix)]
#[test]
fn native_witness_publication_failure_keeps_original_grade_and_scoped_diagnostic() {
    run_native_agent_terminal_control(NativeAgentControl::WitnessPublicationCollision);
}

fn run_native_agent_terminal_control(agent_control: NativeAgentControl) {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: false,
        reward_strategy: "mean",
        agent_control,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: true,
        first_verifier_fault: false,
        final_reward_matches: true,
        later_verifier_fault: None,
        expected_steps: 2,
        expected_reward: if agent_control == NativeAgentControl::WitnessPublicationCollision {
            None
        } else {
            Some(1.0)
        },
    });
}

#[test]
fn one_explicit_step_uses_original_prepared_singleton_through_native_export() {
    run_multi_step_gate_control(MultiStepGateCase {
        is_explicit_single_step: true,
        reward_strategy: "final",
        agent_control: NativeAgentControl::Submit,
        first_gate_declaration: "min_reward = {}",
        first_reward_matches: true,
        first_verifier_fault: false,
        final_reward_matches: false,
        later_verifier_fault: None,
        expected_steps: 1,
        expected_reward: Some(1.0),
    });
}

#[test]
fn one_explicit_step_cancellation_before_verification_writes_not_run_interrupted() {
    run_explicit_one_step_cancellation_control(ExplicitOneStepCancellation::BeforeVerification);
}

#[test]
fn one_explicit_step_cancellation_after_verification_rewrites_terminal_not_run() {
    run_explicit_one_step_cancellation_control(ExplicitOneStepCancellation::AfterVerification);
}

fn run_explicit_one_step_cancellation_control(point: ExplicitOneStepCancellation) {
    run_multi_step_gate_control_with_cancellation(
        MultiStepGateCase {
            is_explicit_single_step: true,
            reward_strategy: "final",
            agent_control: NativeAgentControl::Submit,
            first_gate_declaration: "min_reward = {}",
            first_reward_matches: true,
            first_verifier_fault: false,
            final_reward_matches: false,
            later_verifier_fault: None,
            expected_steps: 1,
            expected_reward: Some(1.0),
        },
        Some(point),
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeAgentControl {
    Submit,
    ModelBudget,
    ContentFilter,
    FirstWallTimeout,
    RootPublicationCollision,
    WitnessPublicationCollision,
}

/// A real create-new collision in the ordinary singleton's original binding
/// must preserve EEXIST and drain the frozen environment before returning.
#[test]
fn ordinary_task_agent_stage_collision_still_drains_worker_environment() {
    use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
    use serde_json::json;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
                let root = tempfile::tempdir().unwrap();
                let output = root.path().join("drain-error");
                let model_output = output.clone();
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let model = tokio::task::spawn_local(async move {
                    let mut calls = 0;
                    // Shell protocol 2 requires consecutive submit confirmations.
                    for (index, tool, arguments) in [
                        (0, "bash", r#"{"command":"write answer.txt 42"}"#),
                        (1, "submit", "{}"),
                        (2, "submit", "{}"),
                    ] {
                        let (mut stream, _) = listener.accept().await.unwrap();
                        let mut head = Vec::new();
                        while !head.ends_with(b"\r\n\r\n") {
                            assert!(head.len() < 64 * 1024);
                            head.push(stream.read_u8().await.unwrap());
                        }
                        let head = String::from_utf8(head).unwrap();
                        let length = head
                            .lines()
                            .filter_map(|line| line.split_once(':'))
                            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                            .unwrap()
                            .1
                            .trim()
                            .parse::<usize>()
                            .unwrap();
                        assert!(length < 1024 * 1024);
                        let mut body = vec![0; length];
                        stream.read_exact(&mut body).await.unwrap();
                        let request: Value = serde_json::from_slice(&body).unwrap();
                        assert_eq!(request["stream"], true);
                        if index == 2 {
                            let trial_path = model_output.join("trials/m/drain-error/rep-0/trial-0");
                            #[cfg(unix)]
                            {
                                let trial = aiperf_core::fsio::artifact_file::open_directory_no_follow(
                                    &trial_path,
                                )
                                .unwrap();
                                aiperf_core::fsio::artifact_file::write_create_new_at(
                                    &trial,
                                    "agent-stage.json",
                                    b"occupied-agent-stage\n",
                                )
                                .unwrap();
                            }
                            #[cfg(not(unix))]
                            aiperf_core::fsio::artifact_file::write_create_new(
                                &trial_path.join("agent-stage.json"),
                                b"occupied-agent-stage\n",
                            )
                            .unwrap();
                        }
                        calls += 1;
                        let call = json!({
                            "id": format!("completion-{index}"),
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": "m",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": format!("call-{index}"),
                                        "type": "function",
                                        "function": {"name": tool, "arguments": arguments}
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        let terminal = json!({
                            "id": format!("completion-{index}"),
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": "m",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
                        });
                        let response = format!("data: {call}\n\ndata: {terminal}\n\ndata: [DONE]\n\n").into_bytes();
                        let header = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", response.len());
                        stream.write_all(header.as_bytes()).await.unwrap();
                        stream.write_all(&response).await.unwrap();
                        stream.shutdown().await.unwrap();
                    }
                    calls
                });
                let task_root = tempfile::tempdir().unwrap();
                std::fs::create_dir(task_root.path().join("environment")).unwrap();
                std::fs::create_dir(task_root.path().join("tests")).unwrap();
                std::fs::write(
                    task_root.path().join("environment/fake-image.json"),
                    br#"{"task":"drain-error","files":{"answer.txt":"41"}}"#,
                )
                .unwrap();
                std::fs::write(task_root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
                std::fs::write(
                    task_root.path().join("tests/fake-expect.json"),
                    br#"{"answer.txt":"42"}"#,
                )
                .unwrap();
                std::fs::write(
                    task_root.path().join("task.toml"),
                    "schema_version = \"1.0\"\n[task]\nname = \"drain-error\"\n[environment]\nworkdir = \"/testbed\"\n",
                )
                .unwrap();
                std::fs::write(
                    task_root.path().join("instruction.md"),
                    "Change answer.txt to 42, then submit.\n",
                )
                .unwrap();
                std::fs::write(task_root.path().join("environment/Dockerfile"), "FROM scratch\n")
                    .unwrap();
                let imported = crate::source::import::HarborImporter::new(
                    &crate::source::import::NativeSourceAcquirer,
                )
                .import(
                    &crate::source::import::HarborSource::local(task_root.path().to_string_lossy())
                        .unwrap(),
                )
                .unwrap();
                let task = BoundHarborTask::bind_package_program(&imported, "drain-error", None)
                    .unwrap();
                let plan = task.imported().unwrap().package.execution_plan();
                assert!(!plan.is_multi_step(), "the original direct arm owns this collision");
                assert_eq!(plan.steps().len(), 1);
                let configured: EvalRunConfig = serde_json::from_value(json!({
                    "schema": "aiperf.eval/1",
                    "dataset": {"kind":"harbor", "lock":"/unused/lock.json", "tasks":["drain-error"], "max_source_bytes":1048576, "max_source_entries":100},
                    "endpoint_profiles": {"m": {"urls":[format!("http://{address}/v1")], "model":"m", "streaming":true}},
                    "agent": {"kind":"native", "preset":"aiperf-shell-v1", "limits":{"model_calls":4, "wall_time_seconds":60.0}, "sampling":{"temperature":0.0, "max_output_tokens":128}},
                    "sandbox": {"verify":"fresh", "verifier_egress":"none"},
                    "capture": {"raw":true}
                }))
                .unwrap();
                let state = FakeContainerState::new(FakeScript::default());
                let provider = LocalProvider::Fake(state.clone());
                let cancellation = RunCancellation::new();
                let error = tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    Box::pin(run_task(&configured, &task, &output, &provider, &cancellation)),
                )
                .await
                .expect("the failing stage must settle")
                .unwrap_err();
                // Snapshot before any join or yield can let a queued reaper hide a
                // missing drain. The real immutable writer must remain the cause.
                let log = state.log();
                let cleanup_at_execution_return = (
                    state.live_containers(),
                    log.iter().filter(|entry| entry.starts_with("delete:")).count(),
                );
                assert_eq!(error.to_string(), "persisting original agent-stage binding");
                assert_eq!(
                    error
                        .root_cause()
                        .downcast_ref::<std::io::Error>()
                        .expect("the original publication I/O error remains the cause")
                        .kind(),
                    std::io::ErrorKind::AlreadyExists,
                    "{error:?}",
                );
                let trial = output.join("trials/m/drain-error/rep-0/trial-0");
                assert_eq!(std::fs::read(trial.join("agent-stage.json")).unwrap(), b"occupied-agent-stage\n");
                assert!(!trial.join("trial.json").try_exists().unwrap());
                assert!(!trial.join("verify-0").try_exists().unwrap());
                assert!(!output.join("journal.jsonl").try_exists().unwrap());
                assert!(log.iter().any(|entry| entry.starts_with("freeze:")), "{log:?}");
                assert!(!log.iter().any(|entry| entry.starts_with("verify:")), "{log:?}");
                assert_eq!(cleanup_at_execution_return, (0, 1), "{log:?}");
                assert_eq!(
                    tokio::time::timeout(std::time::Duration::from_secs(30), model)
                        .await
                        .expect("the scripted model must finish")
                        .unwrap(),
                    3,
                );
                let log = state.log();
                assert_eq!(
                    (state.live_containers(), log.iter().filter(|entry| entry.starts_with("delete:")).count()),
                    (0, 1),
                    "{log:?}",
                );
                assert_eq!(std::fs::read(trial.join("agent-stage.json")).unwrap(), b"occupied-agent-stage\n");
                assert!(!trial.join("trial.json").try_exists().unwrap());
                assert!(!trial.join("verify-0").try_exists().unwrap());
                assert!(!output.join("journal.jsonl").try_exists().unwrap());
                assert!(!log.iter().any(|entry| entry.starts_with("verify:")), "{log:?}");
            });
        })
        .unwrap()
        .join()
        .unwrap();
}
