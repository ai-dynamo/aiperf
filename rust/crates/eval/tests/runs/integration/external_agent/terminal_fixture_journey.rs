// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Framed `terminal_v1` shared-trial journey over the real trusted-helper Docker
//! fixture transport. Unlike the scripted-mechanism journeys in `terminal`'s tests,
//! the protocol bytes cross real process pipes through the embedded command
//! authority while the shared lifecycle (`prepare_external_driver` →
//! `run_prepared_terminal` → `validate_agent_protocol_settlement`) keeps framing,
//! the absolute Driver deadline, half-close and stop/cleanup precedence. The
//! fixture-only mechanism wrapper never qualifies production admission.
#![cfg(target_os = "linux")]

use crate::model::wire::task::runtime::{CommandState, SettlementCause, TaskRole};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::docker::task_fixture::{
    FixtureInteractiveMechanism, harness, host_fixture_groups, write_record, write_record_config,
};
use aiperf_eval::execution::Deadline;
use aiperf_eval::execution::contracts::adapter_protocol::{
    AdapterEnvelope, AdapterMessage, HostEnvelope, HostMessage, ProtocolCapability,
};
use aiperf_eval::execution::contracts::capture_evidence::ExternalCaptureSession;
use aiperf_eval::execution::contracts::execution::AUTHORITY_SOURCE_DIRECTORY;
use aiperf_eval::execution::contracts::external_driver::test_support::{
    TERMINAL_TASK, terminal_fixture_with_driver,
};
use aiperf_eval::execution::contracts::external_driver::{
    NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
};
use aiperf_eval::execution::task_runtime::{
    EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest, TaskMechanism,
};
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Duration;

use aiperf_eval::runs::external_agent::terminal::run_prepared_terminal;

/// One real child script per case: it logs the exact framed lines it receives,
/// answers Ready/candidate, then either honors stdin EOF (natural exit, no Stop)
/// or ignores it (two-second grace, then the runtime's own Stop settles it).
///
/// Each case owns its fixture, workspace, trial and child process — no shared
/// mutable state — so the harness can run the two cases in parallel.
async fn framed_terminal_journey_for_driver_case(ignore_eof: bool) {
    let Some(harness) = harness(aiperf_core::clock::RealClock::new()) else {
        return;
    };
    assert!(
        !harness.mechanism.supports_agent_protocol(),
        "the production mechanism keeps refusing interactive admission"
    );
    let workspace = tempfile::tempdir().unwrap();
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    let workspace_str = canonical.to_str().expect("fixture workspace path is UTF-8");
    let helper = canonical
        .join(AUTHORITY_SOURCE_DIRECTORY)
        .join("command-authority");
    std::fs::write(
        harness.fixture.join("real-command-authority"),
        helper.as_os_str().as_encoded_bytes(),
    )
    .unwrap();
    let image = format!("sha256:{}", "a".repeat(64));
    write_record(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &image,
        &canonical,
        "t1",
    );
    let mut task_spec = ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: image.clone(),
        workdir: workspace_str.into(),
        environment: BTreeMap::new(),
        secret_environment: BTreeMap::new(),
        network_lease: "none".into(),
        // The fixture executes the helper as the host user; no root request.
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: None,
    };
    // The stock fixture configs carry no WorkingDir, which resolves to "/";
    // pin the real workspace so the child's cwd-relative transcript lands in
    // it. serde_json escapes the path for any representable test directory.
    write_record_config(
        &harness.fixture,
        &serde_json::json!({
            "User": "",
            "Hostname": "",
            "Env": null,
            "WorkingDir": workspace_str,
        })
        .to_string(),
    );
    task_spec.workspace = Some((workspace.path().to_path_buf(), "/work".into()));
    task_spec
        .environment
        .insert("PATH".into(), "/usr/bin:/bin".into());

    // Sealed/staged correspondence: the package's container argv is
    // "/" + executable, so the package-relative executable equals the host
    // workspace path minus its leading slash; the framed script staged below
    // at that absolute path is exactly what the sealed argv names.
    let driver_executable = format!("{}/tools/driver.sh", workspace_str.trim_start_matches('/'));
    // The driver script is constant per case: it logs every received line and
    // answers from fixture-owned payload files populated once the trial (and
    // its trial correlation) exists, so the package seals exactly the bytes
    // that execute — no trial-id/digest cycle.
    let trailer = if ignore_eof {
        "exec sleep 30"
    } else {
        "while IFS= read -r line; do printf '%s\\n' \"$line\" >> .journey-transcript; done"
    };
    let script = format!(
        "#!/bin/sh\n\
         IFS= read -r hello\n\
         printf '%s\\n' \"$hello\" >> .journey-transcript\n\
         IFS= read -r ready < .journey-ready\n\
         printf '%s\\n' \"$ready\"\n\
         IFS= read -r request\n\
         printf '%s\\n' \"$request\" >> .journey-transcript\n\
         IFS= read -r candidate < .journey-candidate\n\
         printf '%s\\n' \"$candidate\"\n\
         {trailer}\n"
    );
    let (_, trial) = terminal_fixture_with_driver(
        TERMINAL_TASK,
        b"real-transport-wire",
        &driver_executable,
        script.as_bytes(),
    );
    let ready = String::from_utf8(
        serde_json::to_vec(&AdapterEnvelope::new(
            trial.trial_id().as_str(),
            "startup",
            0,
            "hello",
            AdapterMessage::Ready {
                protocol_version: 1,
                capabilities: vec![ProtocolCapability::Driver],
                implementation_digest: ArtifactDigest::from_bytes(b"external-driver-transaction"),
            },
        ))
        .unwrap(),
    )
    .unwrap();
    let candidate = String::from_utf8(
        serde_json::to_vec(&AdapterEnvelope::new(
            trial.trial_id().as_str(),
            "external-driver-terminal",
            1,
            "external-driver-terminal",
            AdapterMessage::TrialTerminalCandidate {
                output: serde_json::json!({"private":"discard-me"}),
            },
        ))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(canonical.join(".journey-ready"), format!("{ready}\n")).unwrap();
    std::fs::write(
        canonical.join(".journey-candidate"),
        format!("{candidate}\n"),
    )
    .unwrap();
    let driver_dir = canonical.join("tools");
    std::fs::create_dir(&driver_dir).unwrap();
    let driver = driver_dir.join("driver.sh");
    std::fs::write(&driver, &script).unwrap();
    assert_eq!(
        std::fs::read(&driver).unwrap(),
        script.as_bytes(),
        "staged driver bytes are exactly the package-sealed bytes"
    );
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&driver, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let clock = harness.clock.clone();
    let fixture = harness.fixture.clone();
    let mechanism = Rc::new(FixtureInteractiveMechanism {
        inner: Rc::new(harness.mechanism),
        has_interactive_support: true,
    });
    tokio::task::LocalSet::new()
        .run_until(async {
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let proof_reaper = reaper.clone();
            let mut proof = tokio::task::spawn_local(async move {
                let label = EnvLabel::new("runlab1").unwrap();
                let factory = EvalTaskFactory::new(mechanism);
                let prepared_task = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &task_spec,
                        label: &label,
                        task_id: "t1",
                        execution: None,
                        role: TaskRole::Agent,
                    })
                    .unwrap();
                let provision = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                let opened = factory
                    .open_task(
                        &prepared_task,
                        EnvironmentOpenContext {
                            reaper: &proof_reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::CurrentV1(provision),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    std::fs::read(&helper).unwrap(),
                    aiperf_eval::execution::command_authority::BYTES
                );
                opened.task.activate_agent(None).unwrap();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(trial.package(), &trial)
                    .unwrap();
                let opener = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                let original_deadline = opener.deadline().clone();
                let completion = run_prepared_terminal(opener).await.unwrap();
                // Remaining-budget smoke only: the original Driver deadline
                // outlives the journey. Restart detection is pinned by the
                // scripted-mechanism expiry cases in terminal's tests.
                assert!(original_deadline.remaining().is_ok());
                let command_id = completion.settlement.command_id().to_owned();
                let evidence = opened
                    .task
                    .validate_agent_protocol_settlement(completion.settlement)
                    .await
                    .unwrap();
                assert_eq!(evidence.identity(), opened.admission.identity());
                assert_eq!(evidence.command_id(), command_id);
                if ignore_eof {
                    assert_eq!(
                        evidence.state(),
                        CommandState::Settled {
                            exit_code: 137,
                            cause: SettlementCause::Cancelled,
                        },
                        "a Driver ignoring EOF is stopped after the shared two-second grace"
                    );
                    eprintln!("terminal-fixture-journey-witness-executed=framed-eof-grace-stop");
                } else {
                    assert_eq!(
                        evidence.state(),
                        CommandState::Exited { exit_code: 0 },
                        "a Driver honoring EOF exits naturally without a Stop"
                    );
                    eprintln!(
                        "terminal-fixture-journey-witness-executed=framed-natural-exit-no-stop"
                    );
                }
                assert_eq!(
                    completion.receipt.session(),
                    &ExternalCaptureSession::from_resolved_trial(&trial).unwrap()
                );
                let transcript = std::fs::read(canonical.join(".journey-transcript")).unwrap();
                let frames: Vec<HostEnvelope> = transcript
                    .split(|byte| *byte == b'\n')
                    .filter(|bytes| !bytes.is_empty())
                    .map(|bytes| serde_json::from_slice(bytes).unwrap())
                    .collect();
                assert!(
                    matches!(
                        frames.as_slice(),
                        [
                            HostEnvelope {
                                message: HostMessage::Hello { .. },
                                ..
                            },
                            HostEnvelope {
                                message: HostMessage::RequestTrialTerminal { .. },
                                ..
                            },
                        ]
                    ),
                    "exactly one framed Hello/RequestTrialTerminal exchange reached the real child"
                );
                opened.guard.close().await.unwrap();
                assert!(!fixture.join("alive").exists());
            });
            let joined = tokio::time::timeout(Duration::from_secs(240), &mut proof).await;
            let timed_out = joined.is_err();
            let result = match joined {
                Ok(result) => result,
                Err(_) => {
                    proof.abort();
                    proof.await
                }
            };
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
            assert!(
                !timed_out,
                "whole framed journey expired after guard unwinding and reaper drain"
            );
            result.unwrap();
        })
        .await;
}

/// A Driver that honors stdin EOF exits naturally without a Stop.
#[tokio::test(flavor = "current_thread")]
async fn framed_terminal_journey_uses_the_real_docker_helper_transport() {
    if host_fixture_groups().is_none() {
        return;
    }
    framed_terminal_journey_for_driver_case(false).await;
}

/// A Driver that ignores stdin EOF is stopped after the shared two-second grace.
#[tokio::test(flavor = "current_thread")]
async fn framed_terminal_journey_stops_a_driver_that_ignores_eof() {
    if host_fixture_groups().is_none() {
        return;
    }
    framed_terminal_journey_for_driver_case(true).await;
}
