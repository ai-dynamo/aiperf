// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Raw Harness capture uses the real retained command driver and terminal proofs.

use super::*;
use std::io::{Read, Seek};

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn protected_tail_loss_preserves_actual_terminal_but_never_claims_complete_agent_output() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for stopped in [false, true] {
                let fake = FakeMechanism::new();
                let loss = task_protocol::CommandOutputLoss {
                    stdout: true,
                    stderr: false,
                };
                fake.push_command(FakeCommand {
                    stdout: b"prefix".to_vec(),
                    exit_code: 127,
                    is_held: stopped,
                    output_loss: loss,
                    ..Default::default()
                });
                let (opened, reaper, clock) = open(&fake).await;
                opened.task.activate_agent(None).unwrap();
                let command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["actual-cli".into()])
                    .unwrap();
                let mut session = opened
                    .task
                    .start_agent_output(command, &deadline(&clock))
                    .await
                    .unwrap();
                let state = if stopped {
                    session
                        .settle(Duration::from_secs(2))
                        .await
                        .unwrap()
                        .state()
                } else {
                    session.observe(Duration::from_secs(2)).await.unwrap().state
                };
                assert_eq!(
                    state,
                    if stopped {
                        CommandState::Settled {
                            exit_code: 137,
                            cause: SettlementCause::Cancelled,
                        }
                    } else {
                        CommandState::Exited { exit_code: 127 }
                    }
                );
                let output = session.take_output_spool().await.unwrap();
                assert!(!output.is_complete());
                assert_eq!(output.output_loss(), loss);
                assert_eq!(output.settlement().state(), state);
                let mut reader = output.file().try_clone().unwrap();
                reader.rewind().unwrap();
                let mut received = Vec::new();
                reader.read_to_end(&mut received).unwrap();
                assert_eq!(received, b"prefix");
                assert_eq!(output.sha256(), <[u8; 32]>::from(Sha256::digest(b"prefix")));
                assert!(!opened.task.has_live_command());
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn protected_tail_loss_keeps_each_credential_edge_cut_after_authentic_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for stdout in [false, true] {
                for stderr in [false, true] {
                    let loss = task_protocol::CommandOutputLoss { stdout, stderr };
                    let fake = FakeMechanism::new();
                    let out = b"stdout private- middle / private-";
                    let err = b"stderr private- middle / private-";
                    fake.push_command(FakeCommand {
                        stdout: out.to_vec(),
                        stderr: err.to_vec(),
                        exit_code: 127,
                        output_loss: loss,
                        ..Default::default()
                    });
                    let mut input = spec();
                    input
                        .secret_environment
                        .insert("MODEL_KEY".into(), SecretValue::new("private-token"));
                    let (opened, reaper, clock) = open_spec(&fake, &input).await;
                    opened.task.activate_agent(None).unwrap();
                    let command = opened
                        .task
                        .command(CommandPurpose::Agent, vec!["cli".into()])
                        .unwrap();
                    let mut session = opened
                        .task
                        .start_agent_output(command, &deadline(&clock))
                        .await
                        .unwrap();
                    let observed = session
                        .observe_diagnostic(Duration::from_secs(2))
                        .await
                        .unwrap();
                    let expected = |label: &str, lost| {
                        format!(
                            "{label} private- middle / {}",
                            if lost { "[REDACTED]" } else { "private-" }
                        )
                        .into_bytes()
                    };
                    assert_eq!(observed.stdout, expected("stdout", stdout));
                    assert_eq!(observed.stderr, expected("stderr", stderr));
                    assert_eq!(observed.state, CommandState::Exited { exit_code: 127 });
                    assert_eq!(observed.raw_output_bytes, (out.len() + err.len()) as u64);
                    let spool = session.take_output_spool().await.unwrap();
                    assert_eq!(spool.output_loss(), loss);
                    assert_eq!(spool.is_complete(), loss.is_empty());
                    assert_eq!(spool.settlement().state(), observed.state);
                    let mut reader = spool.file().try_clone().unwrap();
                    reader.rewind().unwrap();
                    let mut raw = Vec::new();
                    reader.read_to_end(&mut raw).unwrap();
                    let mut expected_raw = out.to_vec();
                    expected_raw.extend_from_slice(err);
                    assert_eq!(raw, expected_raw);
                    assert_eq!(fake.stops(), 0);
                    opened.guard.close().await.unwrap();
                    reaper.drain().await;
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protected_tail_loss_retains_semantic_cut_only_for_its_original_tool_owner() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for stdout in [false, true] {
                for stderr in [false, true] {
                    let loss = task_protocol::CommandOutputLoss { stdout, stderr };
                    let fake = FakeMechanism::new();
                    let (opened, reaper, clock) = open(&fake).await;
                    let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
                        aiperf_core::model::exchange::redact::SecretValues::new([
                            "task-token".into()
                        ]),
                    );
                    scope
                        .register_tool_owner(1, "original-session", "wire-call")
                        .unwrap();
                    scope
                        .register_tool_owner(2, "unrelated-session", "wire-call")
                        .unwrap();
                    opened.task.bind_persistence_secrets(scope.clone()).unwrap();
                    opened
                        .task
                        .retain_diagnostic_redactions(&[SecretValue::new("task-token")])
                        .unwrap();
                    opened.task.activate_agent(None).unwrap();
                    fake.push_command(FakeCommand {
                        stdout: b"stdout task-".to_vec(),
                        stderr: b"stderr task-".to_vec(),
                        output_loss: loss,
                        ..Default::default()
                    });
                    let command = opened
                        .task
                        .command(CommandPurpose::Agent, vec!["cli".into()])
                        .unwrap();
                    let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
                    let semantic = session.observe(Duration::from_secs(2)).await.unwrap();
                    assert_eq!(semantic.stdout, b"stdout task-");
                    assert_eq!(semantic.stderr, b"stderr task-");
                    let diagnostic = session.observe_diagnostic(Duration::ZERO).await.unwrap();
                    assert_eq!(
                        diagnostic.stdout,
                        if stdout {
                            b"stdout [REDACTED]".as_slice()
                        } else {
                            b"stdout task-"
                        }
                    );
                    assert_eq!(
                        diagnostic.stderr,
                        if stderr {
                            b"stderr [REDACTED]".as_slice()
                        } else {
                            b"stderr task-"
                        }
                    );
                    scope
                        .retain_tool_output(
                            Some(1),
                            "wire-call",
                            session.command_id(),
                            &semantic.stdout,
                            &[],
                        )
                        .unwrap();
                    assert_eq!(
                        scope.withholds_tool(1, "original-session").unwrap(),
                        !loss.is_empty()
                    );
                    assert!(!scope.withholds_tool(1, "unrelated-session").unwrap());
                    fake.push_command(FakeCommand {
                        stdout: b"unrelated task- middle".to_vec(),
                        ..Default::default()
                    });
                    let command = opened
                        .task
                        .command(CommandPurpose::Agent, vec!["unrelated".into()])
                        .unwrap();
                    let mut unrelated =
                        opened.task.start(command, &deadline(&clock)).await.unwrap();
                    let clean = unrelated.observe(Duration::from_secs(2)).await.unwrap();
                    assert_eq!(clean.stdout, b"unrelated task- middle");
                    scope
                        .retain_tool_output(
                            Some(2),
                            "wire-call",
                            unrelated.command_id(),
                            &clean.stdout,
                            &[],
                        )
                        .unwrap();
                    assert!(!scope.withholds_tool(2, "unrelated-session").unwrap());
                    assert_eq!(scope.snapshot().unwrap().redact_bytes(b"task-"), b"task-");
                    assert_eq!(
                        scope.request_generation().unwrap(),
                        u64::from(!loss.is_empty())
                    );
                    opened.guard.close().await.unwrap();
                    reaper.drain().await;
                }
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn harness_stdout_rejects_stdout_loss_but_not_unrelated_stderr_loss() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for stdout in [false, true] {
                let fake = FakeMechanism::new();
                fake.push_command(FakeCommand {
                    stdout: b"archive".to_vec(),
                    output_loss: task_protocol::CommandOutputLoss {
                        stdout,
                        stderr: true,
                    },
                    ..Default::default()
                });
                let (opened, reaper, clock) = open(&fake).await;
                let command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["collect".into()])
                    .unwrap();
                let captured = opened
                    .task
                    .capture_harness_stdout(command, &deadline(&clock))
                    .await;
                if stdout {
                    assert!(matches!(captured, Err(TaskRuntimeError::Protocol)));
                } else {
                    let captured = captured.unwrap();
                    assert!(captured.is_complete());
                    assert!(captured.output_loss().stderr);
                }
                assert!(!opened.task.has_live_command());
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn raw_stdout_survives_retention_and_redaction_without_new_wire() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut source = vec![b'x'; 2 * 1024 * 1024];
            source[..9].copy_from_slice(b"secret\0\xff\n");
            fake.push_command(FakeCommand {
                stdout: source.clone(),
                ..Default::default()
            });
            let mut config = spec();
            config
                .secret_environment
                .insert("TOKEN".into(), SecretValue::new("secret"));
            let (opened, reaper, clock) = open_spec(&fake, &config).await;
            let task = &opened.task;
            let command = task
                .command(CommandPurpose::Harness, vec!["tar".into()])
                .unwrap();
            let output = task
                .capture_harness_stdout(command, &deadline(&clock))
                .await
                .unwrap();
            let mut actual = Vec::new();
            let mut reader = output.file().try_clone().unwrap();
            reader.rewind().unwrap();
            reader.read_to_end(&mut actual).unwrap();
            assert_eq!(actual, source);
            assert_eq!(output.sha256(), <[u8; 32]>::from(Sha256::digest(&source)));
            assert_eq!(output.length(), source.len() as u64);
            assert_eq!(output.settlement().identity(), &task.identity());
            assert_eq!(
                output.settlement().state(),
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(fake.commands().len(), 1);
            assert_eq!(fake.stops(), 0);
            assert!(!task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_agent_output_is_full_and_keeps_actual_exit_without_new_lifetime() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let bytes = vec![b'x'; 2 * 1024 * 1024];
            fake.push_command(FakeCommand {
                stdout: bytes.clone(),
                stderr: b"actual-stderr".to_vec(),
                exit_code: 127,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["actual-cli".into()])
                .unwrap();
            assert!(command.lifetime.is_none());
            let mut session = opened
                .task
                .start_agent_output(command, &deadline(&clock))
                .await
                .unwrap();
            let observed = session
                .observe_diagnostic(Duration::from_secs(2))
                .await
                .unwrap();
            assert_eq!(observed.state, CommandState::Exited { exit_code: 127 });
            assert!(observed.stdout.len() < bytes.len());
            let output = session.take_output_spool().await.unwrap();
            let mut expected = bytes;
            expected.extend_from_slice(b"actual-stderr");
            let mut reader = output.file().try_clone().unwrap();
            reader.rewind().unwrap();
            let mut actual = Vec::new();
            reader.read_to_end(&mut actual).unwrap();
            assert_eq!(actual, expected);
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(output.file().metadata().unwrap().nlink(), 0);
            }
            assert_eq!(output.length(), expected.len() as u64);
            assert_eq!(output.sha256(), <[u8; 32]>::from(Sha256::digest(&expected)));
            assert!(output.includes_stderr());
            assert_eq!(output.settlement().identity(), &opened.task.identity());
            assert_eq!(output.settlement().command_id(), session.command_id());
            assert_eq!(
                output.settlement().state(),
                CommandState::Exited { exit_code: 127 }
            );
            assert_eq!(
                session.take_output_spool().await.err(),
                Some(super::super::TaskCaptureError::Runtime(
                    TaskRuntimeError::Admission
                ))
            );
            assert_eq!(fake.commands().len(), 1);
            assert_eq!(fake.commands()[0].purpose, CommandPurpose::Agent);
            assert_eq!(fake.stops(), 0);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn raw_stdout_requires_harness_and_terminal_status() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for missing_terminal in [false, true] {
                let fake = FakeMechanism::new();
                let (opened, reaper, clock) = open(&fake).await;
                let task = &opened.task;
                let agent = task
                    .command(CommandPurpose::Agent, vec!["true".into()])
                    .unwrap();
                assert!(matches!(
                    task.capture_harness_stdout(agent, &deadline(&clock)).await,
                    Err(TaskRuntimeError::Phase)
                ));
                fake.push_command(FakeCommand {
                    stdout: b"untrusted".to_vec(),
                    omit_terminal: missing_terminal,
                    ..Default::default()
                });
                fake.set_status_success(missing_terminal);
                let command = task
                    .command(CommandPurpose::Harness, vec!["tar".into()])
                    .unwrap();
                assert!(
                    task.capture_harness_stdout(command, &deadline(&clock))
                        .await
                        .is_err()
                );
                assert!(task.has_live_command());
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn dropped_capture_requests_exact_stop_and_retains_slot_until_settlement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            let task = &opened.task;
            let command = task
                .command(CommandPurpose::Harness, vec!["tar".into()])
                .unwrap();
            let limit = deadline(&clock);
            let mut capture = task.capture_harness_stdout(command, &limit);
            assert!(
                std::future::poll_fn(|cx| std::task::Poll::Ready(
                    capture.as_mut().poll(cx).is_pending()
                ))
                .await
            );
            while fake.commands().is_empty() {
                tokio::task::yield_now().await;
            }
            drop(capture);
            let mut retained = task.active_session().unwrap();
            let evidence = retained.settle(Duration::from_secs(2)).await.unwrap();
            assert!(matches!(
                evidence.state(),
                CommandState::Settled {
                    cause: SettlementCause::Cancelled,
                    ..
                }
            ));
            assert_eq!(fake.stops(), 1);
            assert!(!task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unpolled_capture_drop_does_not_launch_a_command() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let task = &opened.task;
            let command = task
                .command(CommandPurpose::Harness, vec!["tar".into()])
                .unwrap();
            let limit = deadline(&clock);
            drop(task.capture_harness_stdout(command, &limit));
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert!(fake.commands().is_empty());
            assert!(!task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}
