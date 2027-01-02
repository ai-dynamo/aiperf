// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual standalone consumer/runtime/verifier controls over explicit fake effects.
//! Native history is seeded under the original installed root, not produced by an SDK.

use std::{cell::Cell, collections::BTreeMap};

use crate::execution::task::harbor::TaskManifest;
use crate::model::wire::task::protocol::CommandOutputLoss;
use crate::runs::trial::fake::{FakeAgentOutput, FakeContainerState, FakeScript};
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::*;

// Every run writes only KiB-scale fixtures and artifacts (a 47-byte seeded
// history, bounded/redacted output, small JSON manifests), well inside the
// shared scratch contract; tmpfs keeps the identical write-then-fsync
// publication path off the contended system disk. This module is already
// cfg(all(test, unix)), which is the include's required gate granularity.
use aiperf_test_support::scratch;

const RAW: &[u8] = b"{\"native\":\"original-standalone-history\",\"version\":1}\n";

#[derive(Clone, Copy, Debug)]
enum Fault {
    None,
    PublicSink,
    PublicObservation,
    BothPublic,
    Retirement,
    OutputTail,
}

// Each test runs its LocalSet on one thread. This is neither process-global
// environment mutation nor a user-facing knob; the guard clears it on panic/drop.
thread_local! {
    static FAULT: Cell<Option<Fault>> = const { Cell::new(None) };
}

struct FaultGuard;
impl FaultGuard {
    fn new(fault: Fault) -> Self {
        FAULT.with(|slot| assert!(slot.replace(Some(fault)).is_none()));
        Self
    }
}
impl Drop for FaultGuard {
    fn drop(&mut self) {
        FAULT.with(|slot| slot.set(None));
    }
}

pub(super) fn fails_sink() -> bool {
    FAULT.with(|slot| {
        matches!(
            slot.get(),
            Some(Fault::PublicSink | Fault::BothPublic | Fault::Retirement)
        )
    })
}

pub(super) fn fails_observation() -> bool {
    FAULT.with(|slot| {
        matches!(
            slot.get(),
            Some(Fault::PublicObservation | Fault::BothPublic)
        )
    })
}

fn config(verify: VerifyMode) -> EvalRunConfig {
    let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": {
            "kind": "harbor", "lock": "never-reopened.lock", "tasks": ["alpha"],
            "max_source_bytes": 1048576, "max_source_entries": 100
        },
        "endpoint_profiles": {
            "p": {"urls": ["http://127.0.0.1:9/v1"], "model": "model", "streaming": true}
        },
        "agent": {
            "kind": "external", "provider": "claude-code",
            "limits": {"wall_time_seconds": 240.0}
        },
        "sandbox": {"verify": "fresh", "verifier_egress": "none"}
    }))
    .unwrap();
    config.sandbox.as_mut().unwrap().verify = verify;
    config.validate().unwrap();
    config
}

fn task() -> BoundHarborTask {
    task_with(PhaseNetwork::NoNetwork)
}

fn task_with(agent_network: PhaseNetwork) -> BoundHarborTask {
    let root = scratch::tempdir();
    std::fs::create_dir(root.path().join("environment")).unwrap();
    std::fs::create_dir(root.path().join("tests")).unwrap();
    std::fs::write(
        root.path().join("environment/fake-image.json"),
        br#"{"task":"alpha","files":{"answer.txt":"41"}}"#,
    )
    .unwrap();
    std::fs::write(root.path().join("tests/test.sh"), "#!/bin/sh\n").unwrap();
    std::fs::write(
        root.path().join("tests/fake-expect.json"),
        br#"{"answer.txt":"42"}"#,
    )
    .unwrap();
    let digest = ArtifactDigest::from_bytes(b"standalone-native-consumer");
    BoundHarborTask::synthetic(
        TaskManifest {
            name: "alpha".into(),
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
            environment: BTreeMap::new(),
            verifier_environment: BTreeMap::new(),
            resources: None,
            agent_network,
            verifier_network: PhaseNetwork::NoNetwork,
            agent_timeout: None,
            verifier_timeout: None,
        },
        "write answer.txt 42",
        root,
    )
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn standalone_native_public_loss_keeps_grade_but_retirement_failure_blocks_verifier() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for verify in [VerifyMode::Fresh, VerifyMode::InPlace] {
                let mut baseline = None;
                for fault in [
                    Fault::None,
                    Fault::PublicSink,
                    Fault::PublicObservation,
                    Fault::BothPublic,
                    Fault::Retirement,
                    Fault::OutputTail,
                ] {
                    let _fault = FaultGuard::new(fault);
                    let config = config(verify);
                    let mut task = task();
                    let state = FakeContainerState::new(FakeScript::default());
                    state
                        .seed_private_root_files(
                            "alpha",
                            BTreeMap::from([(
                                "claude/projects/session.jsonl".into(),
                                RAW.to_vec(),
                            )]),
                        )
                        .unwrap();
                    if matches!(fault, Fault::Retirement) {
                        state.refuse_private_root_retirement("alpha");
                    }
                    if matches!(fault, Fault::OutputTail) {
                        state.script_agent_output(
                            "alpha",
                            vec![
                                Default::default(),
                                FakeAgentOutput {
                                    loss: CommandOutputLoss {
                                        stdout: true,
                                        stderr: false,
                                    },
                                    ..Default::default()
                                },
                            ],
                        );
                    }
                    let output = scratch::tempdir();
                    let run_dir = output.path().join("run");
                    let summary = run_external_task(
                        &config,
                        &mut task,
                        &run_dir,
                        &LocalProvider::Fake(state.clone()),
                        &RunCancellation::new(),
                    )
                    .await
                    .unwrap();
                    let dir = summary.run_dir.join("trials/p/alpha/rep-0/trial-0");
                    let trial = json(&dir.join("trial.json"));
                    if matches!(fault, Fault::None) {
                        assert_eq!(
                            trial["completion"],
                            serde_json::json!({
                                "schema": "aiperf.eval.terminal-completion/1",
                                "disposition": "completed",
                            })
                        );
                        crate::runs::reporting::write_report(&summary.run_dir).unwrap();
                        let report = json(&summary.run_dir.join("report.json"));
                        assert_eq!(report["profiles"]["p"]["complete"], true);
                        assert_eq!(report["profiles"]["p"]["completion"], "complete");
                    }
                    assert!(
                        summary.external.is_some(),
                        "{verify:?}/{fault:?}: no actual CLI terminal"
                    );
                    assert!(!trial["stop"].is_null());
                    assert!(
                        state
                            .private_archive_payloads()
                            .iter()
                            .any(|bytes| bytes.as_slice() == RAW),
                        "{verify:?}/{fault:?}: actual helper never exported original RAW"
                    );
                    let log = state.log();
                    assert_eq!(state.live_containers(), 0);
                    if matches!(fault, Fault::Retirement) {
                        assert!(
                            log.iter()
                                .any(|entry| entry == "private-root-retirement-refused:alpha")
                        );
                        assert!(
                            !log.iter()
                                .any(|entry| entry == "private-root-retired:alpha")
                        );
                        assert!(!log.iter().any(|entry| entry.starts_with("verify:alpha")));
                        assert_eq!(summary.reward, None);
                        assert!(trial["reward"].is_null());
                        assert_eq!(trial["verification"]["kind"], "failed");
                        assert_eq!(trial["verification"]["stage"], "freeze");
                        assert!(!dir.join("provider-native.json").exists());
                        let settlement = json(&dir.join("provider-native-settlement.json"));
                        assert!(settlement["retirement_error"].is_string());
                        continue;
                    }
                    let retired = log
                        .iter()
                        .position(|entry| entry == "private-root-retired:alpha")
                        .unwrap();
                    let settlement = std::fs::read(dir.join("provider-native-settlement.json"))
                        .ok()
                        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                        .unwrap_or(Value::Null);
                    let diagnostics = [
                        "settlement_succeeded",
                        "capture_error",
                        "retirement_error",
                        "observed_selections",
                        "original_output_observed",
                        "original_output_incomplete",
                        "unavailable_sources",
                        "public_artifact_failures",
                    ]
                    .map(|key| (key, settlement[key].clone()))
                    .into_iter()
                    .collect::<BTreeMap<_, _>>();
                    let leaves = [
                        "provider-native.tar",
                        "claude-code.txt",
                        "provider-native.json",
                        "provider-native-settlement.json",
                    ]
                    .map(|name| (name, dir.join(name).is_file()));
                    assert_eq!(
                        trial["verification"]["kind"], "verified",
                        "{verify:?}/{fault:?}: {}; settlement={diagnostics:?}; leaves={leaves:?}",
                        trial["verification"]
                    );
                    let verified = log
                        .iter()
                        .position(|entry| entry.starts_with("verify:alpha"))
                        .unwrap();
                    assert!(
                        retired < verified,
                        "{verify:?}/{fault:?}: physical removal is not original retirement"
                    );
                    // The modeled CLI does not edit answer.txt. The actual fake
                    // verifier computes zero from original41 versus expected42.
                    assert_eq!(summary.reward, Some(0.0));
                    assert_eq!(trial["reward"], 0.0);
                    let axes = (
                        trial["verification"].clone(),
                        trial["reward"].clone(),
                        trial["stop"].clone(),
                        summary.external,
                    );
                    match &baseline {
                        None => baseline = Some(axes),
                        Some(expected) => assert_eq!(&axes, expected, "{verify:?}/{fault:?}"),
                    }
                    if matches!(fault, Fault::PublicSink | Fault::BothPublic) {
                        assert!(!dir.join("provider-native.json").exists());
                        assert!(!dir.join("provider-native.tar").exists());
                    } else {
                        assert!(dir.join("provider-native.json").is_file());
                    }
                    if matches!(fault, Fault::PublicObservation | Fault::BothPublic) {
                        assert!(!dir.join("provider-native-settlement.json").exists());
                    } else {
                        let settlement = json(&dir.join("provider-native-settlement.json"));
                        assert!(settlement["retirement_error"].is_null());
                        assert_eq!(settlement["agent_outcome_observed"], true);
                        assert_eq!(
                            settlement["original_output_observed"],
                            !matches!(fault, Fault::OutputTail)
                        );
                        if matches!(fault, Fault::OutputTail) {
                            assert_eq!(
                                settlement["original_output_incomplete"]["stdout_incomplete"],
                                true
                            );
                            assert!(!dir.join("claude-code.txt").exists());
                            let manifest = json(&dir.join("provider-native.json"));
                            assert!(manifest["original_output"].is_null());
                            assert_eq!(manifest["incomplete_output"]["complete"], false);
                            assert_eq!(manifest["incomplete_output"]["stdout_incomplete"], true);
                            assert!(
                                manifest["incomplete_output"]["received_bytes"]
                                    .as_u64()
                                    .unwrap()
                                    > 0
                            );
                        }
                        assert!(settlement["observed_selections"].as_u64().unwrap() > 0);
                        if matches!(fault, Fault::PublicSink) {
                            assert!(settlement["capture_error"].is_string());
                            assert!(
                                settlement["public_artifact_failures"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .any(|label| label == "publication")
                            );
                        }
                    }
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn ordinary_trial_labels_output_loss_even_when_optional_native_sidecars_are_withheld() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let cases: &[(&str, &[u8], &[u8], CommandOutputLoss)] = &[
                (
                    "complete-empty",
                    b"",
                    b"",
                    CommandOutputLoss {
                        stdout: false,
                        stderr: false,
                    },
                ),
                (
                    "zero-received-loss",
                    b"",
                    b"",
                    CommandOutputLoss {
                        stdout: true,
                        stderr: false,
                    },
                ),
                (
                    "received-prefix-loss",
                    b"prefix",
                    b"",
                    CommandOutputLoss {
                        stdout: true,
                        stderr: false,
                    },
                ),
                (
                    "stderr-only-loss",
                    b"prefix",
                    b"stderr-prefix",
                    CommandOutputLoss {
                        stdout: false,
                        stderr: true,
                    },
                ),
            ];
            for verify in [VerifyMode::Fresh, VerifyMode::InPlace] {
                let mut baseline = None;
                for &(name, stdout, stderr, loss) in cases {
                    for withheld in [false, true] {
                        let _fault = FaultGuard::new(if withheld {
                            Fault::BothPublic
                        } else {
                            Fault::None
                        });
                        let state = FakeContainerState::new(FakeScript::default());
                        state
                            .seed_private_root_files(
                                "alpha",
                                BTreeMap::from([(
                                    "claude/projects/session.jsonl".into(),
                                    RAW.to_vec(),
                                )]),
                            )
                            .unwrap();
                        state.script_agent_output(
                            "alpha",
                            vec![
                                Default::default(),
                                FakeAgentOutput {
                                    stdout: Some(stdout.to_vec()),
                                    stderr: Some(stderr.to_vec()),
                                    loss,
                                    ..Default::default()
                                },
                            ],
                        );
                        let config = config(verify);
                        let mut task = task();
                        let output = scratch::tempdir();
                        let run_dir = output.path().join("run");
                        let summary = run_external_task(
                            &config,
                            &mut task,
                            &run_dir,
                            &LocalProvider::Fake(state.clone()),
                            &RunCancellation::new(),
                        )
                        .await
                        .unwrap();
                        let dir = summary.run_dir.join("trials/p/alpha/rep-0/trial-0");
                        let trial = json(&dir.join("trial.json"));
                        assert_eq!(summary.reward, Some(0.0));
                        assert_eq!(trial["reward"], 0.0);
                        assert_eq!(trial["verification"]["kind"], "verified");
                        assert_eq!(
                            trial["external_agent"]["termination"],
                            serde_json::json!({"kind": "exited", "code": 0})
                        );
                        let axes = (
                            trial["verification"].clone(),
                            trial["reward"].clone(),
                            trial["stop"].clone(),
                            summary.external,
                        );
                        match &baseline {
                            None => baseline = Some(axes),
                            Some(expected) => {
                                assert_eq!(&axes, expected, "{verify:?}/{name}/withheld={withheld}")
                            }
                        }
                        let external = &trial["external_agent"];
                        let observed = &external["output_observation"];
                        let mut received = stdout.to_vec();
                        received.extend_from_slice(stderr);
                        assert_eq!(external["output_bytes"], received.len() as u64);
                        assert_eq!(observed["received_bytes"], received.len() as u64);
                        assert_eq!(observed["retained_bytes"], received.len() as u64);
                        assert_eq!(observed["complete"], loss.is_empty());
                        assert_eq!(
                            observed["tail"],
                            if loss.is_empty() {
                                "drained"
                            } else {
                                "unknown"
                            }
                        );
                        assert_eq!(observed["stdout_incomplete"], loss.stdout);
                        assert_eq!(observed["stderr_incomplete"], loss.stderr);
                        assert_eq!(observed["retention"], "bounded_redacted_diagnostics");
                        if received.is_empty() {
                            assert_eq!(
                                external["output"],
                                if loss.is_empty() {
                                    "empty"
                                } else {
                                    "incomplete"
                                }
                            );
                            assert!(!dir.join("agent/stdout.txt").exists());
                        } else {
                            assert_eq!(external["output"], "agent/stdout.txt");
                            assert_eq!(
                                std::fs::read(dir.join("agent/stdout.txt")).unwrap(),
                                received
                            );
                        }
                        assert_eq!(dir.join("provider-native.json").exists(), !withheld);
                        assert_eq!(
                            dir.join("provider-native-settlement.json").exists(),
                            !withheld
                        );
                        assert!(
                            state
                                .private_archive_payloads()
                                .iter()
                                .any(|bytes| bytes.as_slice() == RAW)
                        );
                        let log = state.log();
                        let retired = log
                            .iter()
                            .position(|entry| entry == "private-root-retired:alpha")
                            .unwrap();
                        let verified = log
                            .iter()
                            .position(|entry| entry.starts_with("verify:alpha"))
                            .unwrap();
                        assert!(retired < verified);
                        assert_eq!(state.live_containers(), 0);
                    }
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_started_cli_keeps_ordinary_loss_facts_without_outcome_or_native_sidecars() {
    tokio::task::LocalSet::new().run_until(async {
        for verify in [VerifyMode::Fresh, VerifyMode::InPlace] {
            for received in [b"".as_slice(), b"private-".as_slice()] {
                let _fault = FaultGuard::new(Fault::BothPublic);
                let config = config(verify);
                let mut task = task();
                let (mut environment, _) = resolve_provider_environment(&config).unwrap();
                environment.insert(crate::runs::external_agent::provider::INSTRUCTION_VARIABLE.into(), task.inputs.instruction.clone());
                task.inputs.set_provider_environment(
                    ExternalAgentProvider::ClaudeCode, None, environment,
                    BTreeMap::from([("ANTHROPIC_API_KEY".into(), aiperf_workloads::agent::api::environment::SecretValue::new("private-token"))]), vec![],
                );
                let state = FakeContainerState::new(FakeScript::default());
                state.seed_private_root_files("alpha", BTreeMap::from([("claude/projects/session.jsonl".into(), RAW.to_vec())])).unwrap();
                let (signal, started) = tokio::sync::oneshot::channel();
                state.script_agent_output("alpha", vec![Default::default(), FakeAgentOutput {
                    stdout: Some(received.to_vec()), stderr: Some(vec![]),
                    loss: CommandOutputLoss { stdout: true, stderr: false },
                    hold_after_started: Some(signal),
                }]);
                let provider = LocalProvider::Fake(state.clone());
                let cancellation = RunCancellation::new();
                let output = scratch::tempdir();
                let run_dir = output.path().join("run");
                let mut run = Box::pin(run_external_task(&config, &mut task, &run_dir, &provider, &cancellation));
                let summary = tokio::select! {
                    _ = run.as_mut() => panic!("run completed before the actual held CLI Started gate"),
                    ready = started => {
                        ready.unwrap();
                        cancellation.cancel();
                        run.as_mut().await.unwrap()
                    },
                };
                let dir = summary.run_dir.join("trials/p/alpha/rep-0/trial-0");
                let trial = json(&dir.join("trial.json"));
                let cancelled = ExternalTermination::Cancelled { source: aiperf_core::model::agent::cancel::CancelSource::Operator };
                assert_eq!(summary.external, Some(cancelled));
                assert!(summary.stop.is_none());
                assert!(summary.external_wall_time_ns.is_none());
                assert!(summary.reward.is_none());
                assert!(trial["stop"].is_null());
                assert!(trial["ledger"].is_null());
                assert!(trial["reward"].is_null());
                assert_eq!(trial["verification"]["kind"], "not_run");
                assert_eq!(trial["completion"], serde_json::json!({
                    "schema": "aiperf.eval.terminal-completion/1",
                    "disposition": "interrupted",
                }));
                crate::runs::reporting::write_report(&summary.run_dir).unwrap();
                let report = json(&summary.run_dir.join("report.json"));
                assert_eq!(report["profiles"]["p"]["complete"], false);
                assert_eq!(report["profiles"]["p"]["completion"], "incomplete");
                assert_eq!(report["profiles"]["p"]["excluded"], 1);
                assert_eq!(report["profiles"]["p"]["unscored"], 0);
                let external = &trial["external_agent"];
                assert_eq!(external["termination"], serde_json::to_value(cancelled).unwrap());
                assert_eq!(external["command_settlement"], serde_json::json!({"kind": "settled", "exit_code": 137, "cause": "cancelled"}));
                assert_eq!(external["output_bytes"], received.len() as u64);
                let observation = &external["output_observation"];
                assert_eq!(observation["received_bytes"], received.len() as u64);
                assert_eq!(observation["complete"], false);
                assert_eq!(observation["stdout_incomplete"], true);
                assert_eq!(observation["stderr_incomplete"], false);
                assert_eq!(observation["tail"], "unknown");
                if received.is_empty() {
                    assert_eq!(external["output"], "incomplete");
                    assert!(!dir.join("agent/stdout.txt").exists());
                } else {
                    assert_eq!(std::fs::read(dir.join("agent/stdout.txt")).unwrap(), b"[REDACTED]");
                }
                assert_eq!(observation["retained_bytes"], if received.is_empty() { 0 } else { b"[REDACTED]".len() as u64 });
                assert!(!dir.join("provider-native.json").exists());
                assert!(!dir.join("provider-native-settlement.json").exists());
                assert!(state.private_archive_payloads().iter().any(|bytes| bytes.as_slice() == RAW));
                assert!(state.log().iter().any(|entry| entry == "private-root-retired:alpha"));
                assert!(!state.log().iter().any(|entry| entry.starts_with("verify:alpha")));
                assert_eq!(state.live_containers(), 0);
                // The recorded disposition lets the report tell this operator
                // cancellation from a finished-but-unverifiable trial, so the
                // run cannot read as complete.
                assert_eq!(
                    trial["completion"],
                    serde_json::json!({
                        "schema": "aiperf.eval.terminal-completion/1",
                        "disposition": "interrupted"
                    })
                );
                let run = crate::runs::reporting::reader::read_run_dir(&summary.run_dir).unwrap();
                assert_eq!(
                    run.journal_complete,
                    Some(false),
                    "an operator-interrupted external seed run is not complete"
                );
                assert_eq!(
                    run.profiles["p"].tasks[0].repetitions[0].classification,
                    crate::model::report::classification::TrialClassification::Excluded {
                        reason:
                            crate::model::report::classification::ExclusionReason::Cancelled,
                    }
                );
            }
        }
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn ordinary_public_diagnostics_mask_only_lost_stream_credential_edges() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for verify in [VerifyMode::Fresh, VerifyMode::InPlace] {
                for stdout in [false, true] {
                    for stderr in [false, true] {
                        let loss = CommandOutputLoss { stdout, stderr };
                        // Diagnostic persistence must be safe even when both optional
                        // native sidecars are unavailable; no process environment edits.
                        let _fault = FaultGuard::new(Fault::BothPublic);
                        let config = config(verify);
                        let mut task = task();
                        let (mut environment, _) = resolve_provider_environment(&config).unwrap();
                        environment.insert(
                            crate::runs::external_agent::provider::INSTRUCTION_VARIABLE.into(),
                            task.inputs.instruction.clone(),
                        );
                        task.inputs.set_provider_environment(
                            ExternalAgentProvider::ClaudeCode,
                            None,
                            environment,
                            BTreeMap::from([(
                                "ANTHROPIC_API_KEY".into(),
                                aiperf_workloads::agent::api::environment::SecretValue::new(
                                    "private-token",
                                ),
                            )]),
                            vec![],
                        );
                        let state = FakeContainerState::new(FakeScript::default());
                        state
                            .seed_private_root_files(
                                "alpha",
                                BTreeMap::from([(
                                    "claude/projects/session.jsonl".into(),
                                    RAW.to_vec(),
                                )]),
                            )
                            .unwrap();
                        let out = b"stdout private- middle / private-";
                        let err = b"stderr private- middle / private-";
                        state.script_agent_output(
                            "alpha",
                            vec![
                                Default::default(),
                                FakeAgentOutput {
                                    stdout: Some(out.to_vec()),
                                    stderr: Some(err.to_vec()),
                                    loss,
                                    ..Default::default()
                                },
                            ],
                        );
                        let output = scratch::tempdir();
                        let run_dir = output.path().join("run");
                        let summary = run_external_task(
                            &config,
                            &mut task,
                            &run_dir,
                            &LocalProvider::Fake(state.clone()),
                            &RunCancellation::new(),
                        )
                        .await
                        .unwrap();
                        let dir = summary.run_dir.join("trials/p/alpha/rep-0/trial-0");
                        let trial = json(&dir.join("trial.json"));
                        assert_eq!(summary.reward, Some(0.0));
                        assert_eq!(trial["reward"], 0.0);
                        assert_eq!(trial["verification"]["kind"], "verified");
                        assert_eq!(
                            trial["external_agent"]["termination"],
                            serde_json::json!({"kind": "exited", "code": 0})
                        );
                        let expected = |label: &str, lost| {
                            format!(
                                "{label} private- middle / {}",
                                if lost { "[REDACTED]" } else { "private-" }
                            )
                            .into_bytes()
                        };
                        let mut projected = expected("stdout", stdout);
                        projected.extend(expected("stderr", stderr));
                        assert_eq!(
                            std::fs::read(dir.join("agent/stdout.txt")).unwrap(),
                            projected
                        );
                        let observed = &trial["external_agent"]["output_observation"];
                        assert_eq!(observed["received_bytes"], (out.len() + err.len()) as u64);
                        assert_eq!(observed["retained_bytes"], projected.len() as u64);
                        assert_eq!(observed["complete"], loss.is_empty());
                        assert_eq!(observed["stdout_incomplete"], stdout);
                        assert_eq!(observed["stderr_incomplete"], stderr);
                        assert!(!dir.join("provider-native.json").exists());
                        assert!(!dir.join("provider-native-settlement.json").exists());
                        assert!(
                            state
                                .private_archive_payloads()
                                .iter()
                                .any(|bytes| bytes.as_slice() == RAW)
                        );
                        let log = state.log();
                        let retired = log
                            .iter()
                            .position(|entry| entry == "private-root-retired:alpha")
                            .unwrap();
                        let verified = log
                            .iter()
                            .position(|entry| entry.starts_with("verify:alpha"))
                            .unwrap();
                        assert!(retired < verified);
                        assert_eq!(state.live_containers(), 0);
                    }
                }
            }
        })
        .await;
}
