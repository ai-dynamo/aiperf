// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Source-adapted protocol dialogue proofs retain one command and explicit EOF.

use super::*;
use crate::execution::contracts::external_driver::{
    NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
};
use crate::execution::contracts::resolved_trial::{
    EvalRunId, NativeGraphSuiteManifest, ResolvedTrial, ResourceLeaseRequest, SuiteEntrySpec,
};
use crate::execution::task_runtime::TaskCommandAdapterProcess;
use crate::model::core::identity::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
use crate::model::core::{TrialDefinition, TrialLimits};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use std::{cell::Cell, fs, future::Future, num::NonZeroUsize};

#[tokio::test(flavor = "current_thread")]
async fn timeout_and_canceled_wait_preserve_generation_until_natural_exit() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: b"ready\n".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap();
            let prepared = TerminalV1ExternalDriverFactory.prepare(&imported.package, &trial).unwrap().with_keyless_endpoint(endpoint.clone());
            let opener = opened.task.prepare_external_driver(prepared, &trial, &opened.admission).unwrap();
            assert!(opener.keyless_endpoint() == Some(&endpoint));
            assert_eq!(opener.identity(), &opened.task.identity());
            assert!(opener.deadline().remaining().is_ok());
            assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
            assert!(fake.commands().is_empty());
            let (_driver, session) = opener.open(&deadline(&clock)).await.unwrap();
            assert_eq!(fake.commands()[0].argv, ["/tools/driver.sh"]);
            let mut session = session;
            assert_eq!(session.read_stdout(Duration::from_secs(1)).await.unwrap(), b"ready\n");
            session.write_stdin(b"", Duration::from_secs(1)).await.unwrap();
            session.write_stdin(b"turn\n", Duration::from_secs(1)).await.unwrap();
            assert_eq!(session.read_stdout(Duration::from_secs(1)).await.unwrap(), b"turn\n");
            let id = session.command_id().to_owned();
            assert!(matches!(
                session.wait_terminal(Duration::ZERO).await,
                Err(TaskRuntimeError::Deadline)
            ));
            tokio::select! {
                biased;
                _ = session.read_stdout(Duration::from_secs(60)) => panic!("live protocol stream ended"),
                _ = tokio::task::yield_now() => {},
            }
            drop(session);
            assert!(opened.task.has_live_command());
            assert_eq!(fake.stops(), 0);
            let mut original = opened.task.active_session().unwrap();
            assert_eq!(original.command_id(), id);
            fake.release();
            tokio::task::yield_now().await;
            assert!(opened.task.has_live_command());
            assert!(matches!(original.read_stdout(Duration::ZERO).await, Err(TaskRuntimeError::Deadline)));
            original.close_stdin(Duration::from_secs(1)).await.unwrap();
            assert!(matches!(original.close_stdin(Duration::from_secs(1)).await, Err(TaskRuntimeError::Admission)));
            assert!(matches!(original.write_stdin(b"late", Duration::from_secs(1)).await, Err(TaskRuntimeError::Admission)));
            let evidence = original.wait_terminal(Duration::from_secs(1)).await.unwrap();
            let evidence = opened.task.validate_agent_protocol_settlement(evidence).await.unwrap();
            assert_eq!(evidence.command_id(), id);
            assert_eq!(evidence.identity(), &opened.task.identity());
            assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
            let facts = crate::model::wire::external_agent::ExternalTerminalRecord::new(
                ArtifactDigest::from_bytes(b"fixture-session"),
                ArtifactDigest::from_bytes(b"fixture-receipt"),
                evidence.identity().clone(),
                evidence.command_id().to_owned(),
                evidence.state(),
            ).unwrap();
            let document = serde_json::to_value(&facts).unwrap();
            assert_eq!(document["schema_version"], 1);
            assert_eq!(serde_json::from_value::<crate::model::wire::external_agent::ExternalTerminalRecord>(document.clone()).unwrap(), facts);
            for cause in [SettlementCause::Cancelled, SettlementCause::Deadline, SettlementCause::Quiescence] {
                let settled = crate::model::wire::external_agent::ExternalTerminalRecord::new(
                    facts.capture_session_digest().clone(), facts.receipt_digest().clone(),
                    facts.identity().clone(), facts.command_id().to_owned(),
                    CommandState::Settled { exit_code: 137, cause },
                ).unwrap();
                assert_eq!(serde_json::from_value::<crate::model::wire::external_agent::ExternalTerminalRecord>(serde_json::to_value(&settled).unwrap()).unwrap(), settled);
            }
            let mut unknown_identity = document.clone();
            unknown_identity["identity"]["unknown"] = serde_json::json!(true);
            assert!(serde_json::from_value::<crate::model::wire::external_agent::ExternalTerminalRecord>(unknown_identity).is_err());
            for (field, value) in [
                ("schema_version", serde_json::json!(2)),
                ("command_id", serde_json::json!("")),
                ("state", serde_json::json!({ "kind": "running" })),
                ("state", serde_json::json!({ "kind": "settled", "exit_code": 137, "cause": "unknown" })),
                ("state", serde_json::json!({ "kind": "exited", "exit_code": 0, "unknown": true })),
                ("unknown", serde_json::json!(true)),
            ] {
                let mut invalid = document.clone();
                invalid[field] = value;
                assert!(serde_json::from_value::<crate::model::wire::external_agent::ExternalTerminalRecord>(invalid).is_err());
            }
            assert!(!opened.task.has_live_command());
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            assert_eq!(fake.stops(), 0);
            assert_eq!(fake.commands().len(), 1);
            assert_eq!(fake.command_stdin(), vec![b"turn\n".to_vec()]);
            assert!(original.read_stdout(Duration::from_secs(1)).await.unwrap().is_empty());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_without_protocol_or_transport_proof_remains_fenced() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for omit_terminal in [true, false] {
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                fake.push_command(FakeCommand {
                    omit_terminal,
                    ..Default::default()
                });
                fake.set_status_success(omit_terminal);
                let (opened, reaper, clock) = open(&fake).await;
                opened.task.activate_agent(None).unwrap();
                let mut command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["driver".into()])
                    .unwrap();
                command.lifetime = Some(Duration::from_secs(60));
                let _ = opened
                    .task
                    .start_agent_protocol(command, &deadline(&clock))
                    .await;
                let mut session = opened.task.active_session().unwrap();
                session.close_stdin(Duration::from_secs(1)).await.unwrap();
                assert!(session.wait_terminal(Duration::from_secs(1)).await.is_err());
                assert!(opened.task.has_live_command());
                assert_eq!(fake.stops(), 0);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn close_interrupts_protocol_read_without_fabricating_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["driver".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            let mut session = session;
            let (waited, closed) = tokio::join!(
                session.read_stdout(Duration::from_secs(60)),
                opened.guard.close(),
            );
            assert!(matches!(waited, Err(TaskRuntimeError::Closed)));
            closed.unwrap();
            assert_eq!(fake.stops(), 0);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_overflow_remains_failed_after_eof_and_protected_exit_zero() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: vec![
                    b'x';
                    crate::execution::contracts::RetainedOutputStream::HEAD_BYTES
                        + crate::execution::contracts::RetainedOutputStream::TAIL_BYTES
                        + task_protocol::MAX_FRAME_BYTES
                ],
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let mut session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            session.close_stdin(Duration::from_secs(1)).await.unwrap();
            let evidence = session.wait_terminal(Duration::from_secs(1)).await.unwrap();
            assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
            assert!(matches!(
                opened
                    .task
                    .validate_agent_protocol_settlement(evidence)
                    .await,
                Err(TaskRuntimeError::Transport)
            ));
            assert_eq!(
                session.observe(Duration::ZERO).await.unwrap_err(),
                TaskRuntimeError::Transport
            );
            assert_eq!(
                session.read_stdout(Duration::ZERO).await.unwrap_err(),
                TaskRuntimeError::Transport
            );
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_candidate_survives_protected_natural_exit_before_host_eof() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            let (opened, reaper, clock) = open(&fake).await;
            let state = Rc::new(RefCell::new(ReadyCommand {
                terminal_stdout: Some(b"candidate\n".to_vec()),
                ..Default::default()
            }));
            fake.set_next_transport(ready_transport(
                state.clone(),
                None,
                Box::pin(async { Ok(HelperExit { is_success: true }) }),
            ));
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let mut session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            session
                .write_stdin(b"request\n", Duration::from_secs(1))
                .await
                .unwrap();
            let evidence = session.wait_terminal(Duration::from_secs(1)).await.unwrap();
            assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
            assert_eq!(
                session.read_stdout(Duration::from_secs(1)).await.unwrap(),
                b"candidate\n"
            );
            session.close_stdin(Duration::from_secs(1)).await.unwrap();
            assert_eq!(
                session.observe(Duration::ZERO).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(state.borrow().stdin, b"request\n");
            assert_eq!(state.borrow().eof, 0);
            assert_eq!(state.borrow().stops, 0);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_admission_refuses_unsupported_purpose_input_and_deadline() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            assert!(!factory.supports_agent_protocol());
            assert_eq!(
                (fake.creates(), fake.inspections(), fake.attachments()),
                (0, 0, 0)
            );
            let (opened, reaper, clock) = open(&fake).await;
            let before = (fake.creates(), fake.inspections(), fake.attachments());
            let (imported, trial) = external_authorization_fixture();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap();
            assert!(matches!(
                opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission),
                Err(TaskRuntimeError::Phase)
            ));
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            assert!(matches!(
                opened
                    .task
                    .start_agent_protocol(command.clone(), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Unsupported)
            ));
            fake.set_agent_protocol_support(true);
            assert!(factory.supports_agent_protocol());
            assert!(matches!(
                opened
                    .task
                    .start_agent_protocol(command.clone(), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Phase)
            ));
            opened.task.activate_agent(None).unwrap();
            fake.set_agent_protocol_support(false);
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap();
            assert!(matches!(
                opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission),
                Err(TaskRuntimeError::Unsupported)
            ));
            fake.set_agent_protocol_support(true);
            command.purpose = CommandPurpose::Harness;
            assert!(matches!(
                opened
                    .task
                    .start_agent_protocol(command.clone(), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Phase)
            ));
            command.purpose = CommandPurpose::Agent;
            for lifetime in [None, Some(Duration::ZERO)] {
                command.lifetime = lifetime;
                assert!(matches!(
                    opened
                        .task
                        .start_agent_protocol(command.clone(), &deadline(&clock))
                        .await,
                    Err(TaskRuntimeError::Admission)
                ));
            }
            command.lifetime = Some(Duration::from_secs(60));
            command.stdin = b"ambiguous".to_vec();
            assert!(matches!(
                opened
                    .task
                    .start_agent_protocol(command.clone(), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Admission)
            ));
            command.stdin.clear();
            let expired = Deadline::from_timeout(clock.clone(), Duration::ZERO);
            assert!(matches!(
                opened.task.start_agent_protocol(command, &expired).await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(!opened.task.has_live_command());
            assert!(fake.commands().is_empty());
            assert_eq!(
                (fake.creates(), fake.inspections(), fake.attachments()),
                before
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_pending_input_is_interruptible_by_stop_and_lifetime() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for is_deadline in [false, true] {
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                let sim = Rc::new(SimClock::new());
                let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
                opened.task.activate_agent(None).unwrap();
                let mut command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["tar".into()])
                    .unwrap();
                command.lifetime = Some(if is_deadline {
                    Duration::from_nanos(50)
                } else {
                    Duration::from_secs(60)
                });
                // The retained protocol sender stays open with no queued input.
                let mut session = opened
                    .task
                    .start_agent_protocol(command, &deadline(&clock))
                    .await
                    .unwrap();
                if is_deadline {
                    sim.advance_to(100);
                    assert!(matches!(
                        session.observe(Duration::from_secs(1)).await.unwrap().state,
                        CommandState::Settled {
                            cause: SettlementCause::Deadline,
                            ..
                        }
                    ));
                }
                let evidence = session.settle(Duration::from_secs(1)).await.unwrap();
                assert_eq!(
                    evidence.state(),
                    CommandState::Settled {
                        exit_code: 137,
                        cause: if is_deadline {
                            SettlementCause::Deadline
                        } else {
                            SettlementCause::Cancelled
                        }
                    }
                );
                assert_eq!(
                    session.observe(Duration::ZERO).await.unwrap().state,
                    evidence.state()
                );
                assert_eq!(fake.command_stdin(), vec![Vec::<u8>::new()]);
                assert_eq!(fake.stops(), 1);
                assert!(!opened.task.has_live_command());
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_canceled_reservations_preserve_one_queued_chunk_and_generation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.hold_attach(true);
            fake.push_command(FakeCommand {
                is_interactive: true,
                ..Default::default()
            });
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into(), "100".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let limit = deadline(&clock);
            let pending = opened.task.start_agent_protocol(command.clone(), &limit);
            drop(pending);
            assert!(opened.task.has_live_command());
            let id = opened.task.active_session().unwrap().command_id().to_owned();
            // The canceled reservation keeps its slot, but the concurrent pool
            // admits an independent Agent command below capacity: the second
            // start is not refused Busy. An expired lifetime fails its driver
            // before the held attach, so it never sends a Start.
            let mut extra = command;
            extra.lifetime = Some(Duration::ZERO);
            assert!(matches!(
                opened.task.start(extra, &limit).await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(opened.task.has_live_command());
            // The admitted record is the most recently retained one now, so the
            // original is selected by its captured generation.
            let mut original = opened
                .task
                .active_sessions()
                .into_iter()
                .find(|session| session.command_id() == id)
                .unwrap();
            let mut queued = Box::pin(original.write_stdin(b"one", Duration::from_secs(60)));
            tokio::select! {
                biased;
                _ = &mut queued => panic!("unattached writer acknowledged input"),
                _ = tokio::task::yield_now() => {},
            }
            drop(queued);
            assert!(matches!(original.write_stdin(&vec![0; task_protocol::MAX_FRAME_BYTES + 1], Duration::from_secs(1)).await, Err(TaskRuntimeError::Admission)));
            let mut expired = Box::pin(original.write_stdin(b"expired", Duration::from_nanos(10)));
            tokio::select! {
                biased;
                _ = &mut expired => panic!("full input queue accepted another chunk"),
                _ = tokio::task::yield_now() => {},
            }
            sim.advance_to(20);
            assert_eq!(expired.await, Err(TaskRuntimeError::Deadline));
            let mut expired_eof = Box::pin(original.close_stdin(Duration::from_nanos(10)));
            tokio::select! {
                biased;
                _ = &mut expired_eof => panic!("full input queue accepted expiring EOF"),
                _ = tokio::task::yield_now() => {},
            }
            sim.advance_to(40);
            assert_eq!(expired_eof.await, Err(TaskRuntimeError::Deadline));
            tokio::select! {
                biased;
                _ = original.write_stdin(b"canceled", Duration::from_secs(60)) => panic!("full input queue accepted canceled data"),
                _ = tokio::task::yield_now() => {},
            }
            tokio::select! {
                biased;
                _ = original.close_stdin(Duration::from_secs(60)) => panic!("full input queue accepted canceled EOF"),
                _ = tokio::task::yield_now() => {},
            }
            assert_eq!(original.close_stdin(Duration::ZERO).await, Err(TaskRuntimeError::Deadline));
            fake.hold_attach(false);
            assert_eq!(original.read_stdout(Duration::from_secs(1)).await.unwrap(), b"one");
            let exact = vec![b'b'; task_protocol::MAX_FRAME_BYTES];
            original.write_stdin(&exact, Duration::from_secs(1)).await.unwrap();
            assert_eq!(original.read_stdout(Duration::from_secs(1)).await.unwrap(), exact);
            original.close_stdin(Duration::from_secs(1)).await.unwrap();
            let proof = original.wait_terminal(Duration::from_secs(1)).await.unwrap();
            assert_eq!(proof.state(), CommandState::Exited { exit_code: 0 });
            assert_eq!(proof.command_id(), id);
            let mut expected = b"one".to_vec();
            expected.extend_from_slice(&exact);
            assert_eq!(fake.command_stdin(), vec![expected]);
            assert_eq!(fake.commands().len(), 1);
            assert_eq!(fake.stops(), 0);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_generation_loss_after_status_cannot_mint_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            let (opened, reaper, clock) = open(&fake).await;
            let state = Rc::new(RefCell::new(ReadyCommand {
                terminal_stdout: Some(b"candidate\n".to_vec()),
                ..Default::default()
            }));
            let replaced = fake.clone();
            fake.set_next_transport(ready_transport(
                state.clone(),
                None,
                Box::pin(async move {
                    replaced.replace_generation();
                    Ok(HelperExit { is_success: true })
                }),
            ));
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let mut session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            session
                .write_stdin(b"request\n", Duration::from_secs(1))
                .await
                .unwrap();
            assert!(matches!(
                session.wait_terminal(Duration::from_secs(1)).await,
                Err(TaskRuntimeError::Identity)
            ));
            assert_eq!(
                session.read_stdout(Duration::ZERO).await.unwrap_err(),
                TaskRuntimeError::Identity
            );
            assert_eq!(
                session.observe(Duration::ZERO).await.unwrap_err(),
                TaskRuntimeError::Identity
            );
            assert!(opened.task.has_live_command());
            assert!(matches!(
                opened.task.quiesce_agent(&deadline(&clock)).await,
                Err(TaskRuntimeError::Identity)
            ));
            assert_eq!(state.borrow().stdin, b"request\n");
            assert_eq!(state.borrow().eof, 0);
            assert_eq!(state.borrow().stops, 0);
            opened.guard.close().await.unwrap();
            assert_eq!(fake.deleted_targets(), vec![opened.task.identity()]);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_partial_writer_survives_ack_cancellation_and_timeout() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for is_timeout in [false, true] {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            let state = Rc::new(RefCell::new(ReadyCommand {
                terminal_stdout: Some(b"candidate\n".to_vec()),
                is_stdin_held: true,
                ..Default::default()
            }));
            let release = Rc::new(tokio::sync::Notify::new());
            let completion_release = release.clone();
            let proof_state = state.clone();
            fake.set_next_transport(ready_transport(
                state.clone(),
                None,
                Box::pin(async move {
                    completion_release.notified().await;
                    assert!(!proof_state.borrow().is_input_dropped, "retain original writer through status proof");
                    Ok(HelperExit { is_success: true })
                }),
            ));
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let mut session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            let mut write = Box::pin(session.write_stdin(b"request\n", Duration::from_nanos(10)));
            tokio::select! {
                biased;
                _ = &mut write => panic!("partial transport write acknowledged a complete chunk"),
                _ = async {
                    while !state.borrow().is_stdin_partial { tokio::task::yield_now().await; }
                } => {},
            }
            if is_timeout {
                sim.advance_to(20);
                assert_eq!(write.await, Err(TaskRuntimeError::Deadline));
            } else {
                drop(write);
            }
            assert_eq!(state.borrow().stdin, b"r");
            assert!(!state.borrow().is_input_dropped);
            assert!(opened.task.has_live_command());
            assert!(matches!(session.wait_terminal(Duration::ZERO).await, Err(TaskRuntimeError::Deadline)));
            if !is_timeout {
                let writer = {
                    let mut state = state.borrow_mut();
                    state.is_stdin_held = false;
                    state.writer.take().unwrap()
                };
                writer.wake();
                while state.borrow().stdin != b"request\n" { tokio::task::yield_now().await; }
            }
            release.notify_one();
            let evidence = session.wait_terminal(Duration::from_secs(1)).await.unwrap();
            assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
            if is_timeout {
                assert!(matches!(opened.task.validate_agent_protocol_settlement(evidence).await, Err(TaskRuntimeError::Transport)));
                assert_eq!(session.observe(Duration::ZERO).await.unwrap_err(), TaskRuntimeError::Transport);
                assert_eq!(session.read_stdout(Duration::ZERO).await.unwrap_err(), TaskRuntimeError::Transport);
                assert_eq!(state.borrow().stdin, b"r");
            } else {
                assert_eq!(session.observe(Duration::ZERO).await.unwrap().state, CommandState::Exited { exit_code: 0 });
                assert_eq!(session.read_stdout(Duration::ZERO).await.unwrap(), b"candidate\n");
                session.close_stdin(Duration::from_secs(1)).await.unwrap();
                assert_eq!(state.borrow().stdin, b"request\n");
            }
            tokio::task::yield_now().await;
            assert!(state.borrow().is_input_dropped);
            assert_eq!(state.borrow().eof, 0);
            assert_eq!(state.borrow().stops, 0);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            }
        })
        .await;
}

fn external_authorization_fixture() -> (crate::source::import::ImportedTask, ResolvedTrial) {
    let task = tempfile::tempdir().unwrap();
    fs::create_dir_all(task.path().join("environment")).unwrap();
    fs::create_dir_all(task.path().join("tests")).unwrap();
    fs::create_dir_all(task.path().join("tools")).unwrap();
    fs::write(task.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task.path().join("instruction.md"), "Do work.\n").unwrap();
    fs::write(task.path().join("tests/test.sh"), "exit 0\n").unwrap();
    fs::write(
        task.path().join("task.toml"),
        r#"schema_version = "1.1"

[task]
name = "example/external-authorization"

[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "terminal_v1"
"#,
    )
    .unwrap();
    fs::write(
        task.path().join("adapters.toml"),
        r#"[[adapters]]
id = "driver-adapter"
role = "driver"
argv = ["tools/driver.sh"]
executable = "tools/driver.sh"
"#,
    )
    .unwrap();
    fs::write(task.path().join("tools/driver.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let trial = TrialDefinition::new(
        imported.task.clone(),
        AgentVariantRef::new("external-driver").unwrap(),
        ModelIdentity::new("compatibility", "opaque-driver").unwrap(),
        7,
        PolicyIdentity::new(ArtifactDigest::from_bytes(b"policy")),
        TrialLimits::new(30.0, 30.0).unwrap(),
        ArtifactDigest::from_bytes(b"environment"),
        ArtifactDigest::from_bytes(b"verifier"),
        RuntimeIdentity::new("external").unwrap(),
    )
    .unwrap();
    let manifest = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported(
            imported.clone(),
            trial,
            NonZeroUsize::new(1).unwrap(),
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let trial = manifest
        .resolve(EvalRunId::new(ArtifactDigest::from_bytes(b"external-run")))
        .unwrap()
        .trials()[0]
        .clone();
    (imported, trial)
}

#[tokio::test(flavor = "current_thread")]
async fn prepared_protocol_refuses_expired_allowances_and_foreign_readiness() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in 0..3 {
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                let sim = Rc::new(SimClock::new());
                let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
                let allowance = (case == 1)
                    .then(|| aiperf_core::clock::ClockDeadline::from_started(clock.clone(), 0, 10));
                opened.task.activate_agent(allowance).unwrap();
                let (imported, trial) = external_authorization_fixture();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(&imported.package, &trial)
                    .unwrap();
                if case == 2 {
                    let foreign = FakeMechanism::new();
                    let mut foreign_spec = spec();
                    foreign_spec.image = "sha256:foreign-image".into();
                    let (foreign_opened, foreign_reaper, _) =
                        open_spec_clock(&foreign, &foreign_spec, clock.clone()).await;
                    assert_ne!(foreign_opened.admission.identity(), &opened.task.identity());
                    assert!(matches!(
                        opened.task.prepare_external_driver(
                            prepared,
                            &trial,
                            &foreign_opened.admission
                        ),
                        Err(TaskRuntimeError::Admission)
                    ));
                    foreign_opened.guard.close().await.unwrap();
                    foreign_reaper.drain().await;
                } else {
                    let opener = opened
                        .task
                        .prepare_external_driver(prepared, &trial, &opened.admission)
                        .unwrap();
                    sim.advance_to(if case == 0 { 30_000_000_000 } else { 20 });
                    assert!(matches!(
                        opener.open(&deadline(&clock)).await,
                        Err(TaskRuntimeError::NotStartedDeadline)
                    ));
                }
                assert!(fake.commands().is_empty());
                assert_eq!(fake.attachments(), 0);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

struct OverdueClock {
    inner: Rc<SimClock>,
    armed: Cell<u8>,
    injected: Cell<bool>,
    jump_ns: i64,
}

impl Clock for OverdueClock {
    fn now_ns(&self) -> i64 {
        let remaining = self.armed.get();
        if remaining > 0 {
            self.armed.set(remaining - 1);
            if remaining == 1 {
                self.inner.advance_to(self.jump_ns);
                self.injected.set(true);
            }
        }
        self.inner.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.inner.clone().sleep(duration_ns)
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn prepared_protocol_preserves_absolute_deadline_across_registration() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                is_held: true,
                is_interactive: true,
                ..Default::default()
            });
            let sim = Rc::new(SimClock::new());
            let stepping = Rc::new(OverdueClock {
                inner: sim.clone(),
                armed: Cell::new(0),
                injected: Cell::new(false),
                jump_ns: 10,
            });
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), stepping.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap();
            let opener = opened
                .task
                .prepare_external_driver(prepared, &trial, &opened.admission)
                .unwrap();
            let original = opener.deadline().clone();
            let admission = deadline(&clock);
            stepping.armed.set(2);
            let (_driver, mut session) = opener.open(&admission).await.unwrap();
            assert!(stepping.injected.get());
            assert_eq!(sim.now_ns(), 10);
            let command_id = session.command_id().to_owned();
            assert_eq!(fake.commands().len(), 1);
            sim.advance_to(30_000_000_000);
            assert!(original.remaining().is_err());
            for _ in 0..32 {
                tokio::task::yield_now().await;
            }
            let observed = session.observe(Duration::ZERO).await.unwrap();
            assert!(
                matches!(
                    observed.state,
                    CommandState::Settled {
                        cause: SettlementCause::Deadline,
                        ..
                    }
                ),
                "{observed:?}"
            );
            assert_eq!(fake.stops(), 1);
            assert_eq!(
                opened.task.active_session().unwrap().command_id(),
                command_id
            );
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn protocol_settlement_refuses_foreign_stale_quiesced_and_closed_authority() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for case in 0..4 {
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                let (opened, reaper, clock) = open(&fake).await;
                opened.task.activate_agent(None).unwrap();
                let mut command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["sleep".into()])
                    .unwrap();
                command.lifetime = Some(Duration::from_secs(60));
                let mut session = opened
                    .task
                    .start_agent_protocol(command, &deadline(&clock))
                    .await
                    .unwrap();
                session.close_stdin(Duration::from_secs(1)).await.unwrap();
                let evidence = session.wait_terminal(Duration::from_secs(1)).await.unwrap();
                match case {
                    0 => {
                        let mut command = opened
                            .task
                            .command(CommandPurpose::Agent, vec!["replacement".into()])
                            .unwrap();
                        command.lifetime = Some(Duration::from_secs(60));
                        let mut replacement = opened
                            .task
                            .start_agent_protocol(command, &deadline(&clock))
                            .await
                            .unwrap();
                        replacement
                            .close_stdin(Duration::from_secs(1))
                            .await
                            .unwrap();
                        replacement
                            .wait_terminal(Duration::from_secs(1))
                            .await
                            .unwrap();
                        assert_ne!(session.command_id(), replacement.command_id());
                        // Validation identifies the settled command by the
                        // evidence's own generation: with a concurrent pool a
                        // replacement does not stale the original, whose
                        // retained terminal record still exactly matches.
                        let retained = session.wait_terminal(Duration::ZERO).await.unwrap();
                        opened
                            .task
                            .validate_agent_protocol_settlement(retained)
                            .await
                            .unwrap();
                        // Once a full pool of newer commands evicts the
                        // original's record, its settlement is stale and
                        // refused.
                        for _ in 0..MAX_PARALLEL_TOOL_CALLS {
                            let mut command = opened
                                .task
                                .command(CommandPurpose::Agent, vec!["churn".into()])
                                .unwrap();
                            command.lifetime = Some(Duration::from_secs(60));
                            let mut churn = opened
                                .task
                                .start_agent_protocol(command, &deadline(&clock))
                                .await
                                .unwrap();
                            churn.close_stdin(Duration::from_secs(1)).await.unwrap();
                            churn.wait_terminal(Duration::from_secs(1)).await.unwrap();
                        }
                        assert!(matches!(
                            opened
                                .task
                                .validate_agent_protocol_settlement(evidence)
                                .await,
                            Err(TaskRuntimeError::Identity)
                        ));
                    }
                    1 => {
                        let other_fake = FakeMechanism::new();
                        other_fake.set_agent_protocol_support(true);
                        let mut other_spec = spec();
                        other_spec.image = "foreign-image".into();
                        let (other, other_reaper, other_clock) =
                            open_spec(&other_fake, &other_spec).await;
                        other.task.activate_agent(None).unwrap();
                        let mut command = other
                            .task
                            .command(CommandPurpose::Agent, vec!["foreign".into()])
                            .unwrap();
                        command.lifetime = Some(Duration::from_secs(60));
                        let mut other_session = other
                            .task
                            .start_agent_protocol(command, &deadline(&other_clock))
                            .await
                            .unwrap();
                        other_session
                            .close_stdin(Duration::from_secs(1))
                            .await
                            .unwrap();
                        other_session
                            .wait_terminal(Duration::from_secs(1))
                            .await
                            .unwrap();
                        assert_ne!(&other.task.identity(), evidence.identity());
                        assert!(matches!(
                            other
                                .task
                                .validate_agent_protocol_settlement(evidence)
                                .await,
                            Err(TaskRuntimeError::Identity)
                        ));
                        other.guard.close().await.unwrap();
                        other_reaper.drain().await;
                    }
                    2 => {
                        opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
                        assert!(matches!(
                            opened
                                .task
                                .validate_agent_protocol_settlement(evidence)
                                .await,
                            Err(TaskRuntimeError::Phase)
                        ));
                    }
                    3 => {
                        opened.guard.close().await.unwrap();
                        assert!(matches!(
                            opened
                                .task
                                .validate_agent_protocol_settlement(evidence)
                                .await,
                            Err(TaskRuntimeError::Closed)
                        ));
                        reaper.drain().await;
                        continue;
                    }
                    _ => panic!("unexpected test case"),
                }
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn adapter_cursor_retains_partial_and_trailing_frames_across_cancellation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: b"par".to_vec(),
                stderr: b"diag".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                "http://keyless.example/v1".into(),
            )
            .unwrap();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone());
            let opener = opened
                .task
                .prepare_external_driver(prepared, &trial, &opened.admission)
                .unwrap();
            assert!(opener.keyless_endpoint() == Some(&endpoint));
            assert_eq!(opener.identity(), &opened.task.identity());
            assert!(opener.deadline().remaining().is_ok());
            assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
            assert!(fake.commands().is_empty());
            let original = opener.deadline().clone();
            let bounds = opener.deadlines();
            let (_driver, session) = opener.open(&deadline(&clock)).await.unwrap();
            assert_eq!(fake.commands()[0].argv, ["/tools/driver.sh"]);
            let mut process = TaskCommandAdapterProcess::new(session, original, bounds).unwrap();
            use crate::execution::contracts::adapter_supervision::{AdapterExit, AdapterProcess};
            let mut read = Box::pin(process.read_stdout_frame(64, Duration::from_secs(10)));
            tokio::select! {
                biased;
                _ = &mut read => panic!("partial JSONL frame completed"),
                _ = async { for _ in 0..100 { tokio::task::yield_now().await; } } => {},
            }
            drop(read);
            process
                .write_frame(b"tial\nnext\n", Duration::from_secs(1))
                .await
                .unwrap();
            assert_eq!(
                process
                    .read_stdout_frame(64, Duration::from_secs(1))
                    .await
                    .unwrap(),
                b"partial\n"
            );
            assert_eq!(
                process
                    .read_stdout_frame(64, Duration::from_secs(1))
                    .await
                    .unwrap(),
                b"next\n"
            );
            fake.release();
            process.close_stdin().await.unwrap();
            assert_eq!(
                process.await_exit(Duration::from_secs(1)).await.unwrap(),
                Some(0)
            );
            assert!(process.drain_stderr(3).await.is_err());
            assert_eq!(process.drain_stderr(64).await.unwrap(), b"diag");
            assert!(process.drain_stderr(64).await.unwrap().is_empty());
            let mut observer = process.observer();
            assert_eq!(
                observer.observe(Duration::ZERO).await.unwrap().stderr,
                b"diag"
            );
            assert_eq!(
                process.reap(Duration::from_secs(1)).await.unwrap(),
                AdapterExit::Exited { status: Some(0) }
            );
            let evidence = observer
                .wait_terminal(Duration::from_secs(1))
                .await
                .unwrap();
            opened
                .task
                .validate_agent_protocol_settlement(evidence)
                .await
                .unwrap();
            drop(process);
            assert_eq!(fake.stops(), 0);
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn adapter_read_outlives_observation_window_without_refreshing_operation() {
    tokio::task::LocalSet::new().run_until(async {
            use crate::execution::contracts::adapter_supervision::{AdapterLifecycleDeadlines, AdapterProcess};
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand { stdout: Vec::new(), is_interactive: true, is_held: true, ..Default::default() });
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(180));
            let session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            let original = Deadline::from_timeout(clock.clone(), Duration::from_secs(180));
            let mut process = TaskCommandAdapterProcess::new(session, original, AdapterLifecycleDeadlines::default()).unwrap();
            let mut observer = process.observer();
            let mut read = Box::pin(process.read_stdout_frame(64, Duration::from_secs(120)));
            tokio::select! { biased; _ = &mut read => panic!("silent command read completed"), _ = async { for _ in 0..100 { tokio::task::yield_now().await; } } => {} }
            sim.advance_to(60_000_000_001);
            tokio::select! { biased; result = &mut read => panic!("60-second observation window ended a valid operation: {result:?}"), _ = async { for _ in 0..100 { tokio::task::yield_now().await; } } => {} }
            sim.advance_to(70_000_000_000);
            observer.write_stdin(b"ready\n", Duration::from_secs(1)).await.unwrap();
            assert_eq!(read.await.unwrap(), b"ready\n");
            fake.release();
            process.close_stdin().await.unwrap();
            assert_eq!(process.await_exit(Duration::from_secs(1)).await.unwrap(), Some(0));
            opened.guard.close().await.unwrap(); reaper.drain().await;

    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn adapter_read_retry_tightens_but_never_refreshes_frame_expiry() {
    tokio::task::LocalSet::new().run_until(async {
            use crate::execution::contracts::adapter_supervision::{AdapterLifecycleDeadlines, AdapterProcess};
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand { stdout: Vec::new(), is_interactive: true, is_held: true, ..Default::default() });
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(180));
            let session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            let original = Deadline::from_timeout(clock.clone(), Duration::from_secs(180));
            let mut process = TaskCommandAdapterProcess::new(session, original, AdapterLifecycleDeadlines::default()).unwrap();
            let mut read = Box::pin(process.read_stdout_frame(64, Duration::from_secs(10)));
            tokio::select! { biased; _ = &mut read => panic!("silent command read completed"), _ = async { for _ in 0..100 { tokio::task::yield_now().await; } } => {} }
            drop(read);
            let mut retry = Box::pin(process.read_stdout_frame(64, Duration::from_secs(1)));
            tokio::select! { biased; _ = &mut retry => panic!("short retry completed before expiry"), _ = async { for _ in 0..100 { tokio::task::yield_now().await; } } => {} }
            sim.advance_to(2_000_000_000);
            tokio::select! { biased; result = &mut retry => assert!(result.is_err()), _ = async { for _ in 0..100 { tokio::task::yield_now().await; } } => panic!("shorter retry deadline was ignored") }
            drop(retry);
            assert!(process.read_stdout_frame(64, Duration::from_secs(20)).await.is_err());
            drop(process);
            opened.guard.close().await.unwrap(); reaper.drain().await;

    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn adapter_read_refuses_buffered_frames_after_runtime_close() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::execution::contracts::adapter_supervision::{
                AdapterLifecycleDeadlines, AdapterProcess,
            };
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: b"one\ntwo\n".to_vec(),
                is_interactive: false,
                is_held: false,
                ..Default::default()
            });
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(CommandPurpose::Agent, vec!["sleep".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_secs(180));
            let session = opened
                .task
                .start_agent_protocol(command, &deadline(&clock))
                .await
                .unwrap();
            let original = Deadline::from_timeout(clock.clone(), Duration::from_secs(180));
            let mut process = TaskCommandAdapterProcess::new(
                session,
                original,
                AdapterLifecycleDeadlines::default(),
            )
            .unwrap();
            process.close_stdin().await.unwrap();
            assert_eq!(
                process
                    .read_stdout_frame(64, Duration::from_secs(1))
                    .await
                    .unwrap(),
                b"one\n"
            );
            opened.guard.close().await.unwrap();
            assert!(
                process
                    .read_stdout_frame(64, Duration::from_secs(1))
                    .await
                    .is_err(),
                "closed runtime delivered a buffered frame"
            );
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn adapter_drop_requests_original_stop_without_abandoning_custody() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: b"par".to_vec(),
                stderr: b"diag".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                "http://keyless.example/v1".into(),
            )
            .unwrap();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone());
            let opener = opened
                .task
                .prepare_external_driver(prepared, &trial, &opened.admission)
                .unwrap();
            assert!(opener.keyless_endpoint() == Some(&endpoint));
            assert_eq!(opener.identity(), &opened.task.identity());
            assert!(opener.deadline().remaining().is_ok());
            assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
            assert!(fake.commands().is_empty());
            let original = opener.deadline().clone();
            let bounds = opener.deadlines();
            let (_driver, session) = opener.open(&deadline(&clock)).await.unwrap();
            assert_eq!(fake.commands()[0].argv, ["/tools/driver.sh"]);
            let process = TaskCommandAdapterProcess::new(session, original, bounds).unwrap();
            let observer = process.observer();
            drop(process);
            let evidence = observer
                .wait_terminal(Duration::from_secs(1))
                .await
                .unwrap();
            assert!(matches!(
                evidence.state(),
                CommandState::Settled {
                    cause: SettlementCause::Cancelled,
                    ..
                }
            ));
            assert_eq!(evidence.identity(), &opened.task.identity());
            assert_eq!(fake.stops(), 1);
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn adapter_refuses_partial_eof_and_oversized_frames_without_payload_echo() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (bytes, limit) in [
                (b"private-frame-canary".to_vec(), 64),
                (b"private-frame-canary\n".to_vec(), 4),
            ] {
                let fake = FakeMechanism::new();
                fake.set_agent_protocol_support(true);
                fake.push_command(FakeCommand {
                    stdout: bytes,
                    stderr: b"diag".to_vec(),
                    is_interactive: false,
                    is_held: false,
                    ..Default::default()
                });
                let (opened, reaper, clock) = open(&fake).await;
                opened.task.activate_agent(None).unwrap();
                let (imported, trial) = external_authorization_fixture();
                let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                    "http://keyless.example/v1".into(),
                )
                .unwrap();
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(&imported.package, &trial)
                    .unwrap()
                    .with_keyless_endpoint(endpoint.clone());
                let opener = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                assert!(opener.keyless_endpoint() == Some(&endpoint));
                assert_eq!(opener.identity(), &opened.task.identity());
                assert!(opener.deadline().remaining().is_ok());
                assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
                assert!(fake.commands().is_empty());
                let original = opener.deadline().clone();
                let bounds = opener.deadlines();
                let (_driver, session) = opener.open(&deadline(&clock)).await.unwrap();
                assert_eq!(fake.commands()[0].argv, ["/tools/driver.sh"]);
                let mut process =
                    TaskCommandAdapterProcess::new(session, original, bounds).unwrap();
                use crate::execution::contracts::adapter_supervision::AdapterProcess;
                process.close_stdin().await.unwrap();
                let error = process
                    .read_stdout_frame(limit, Duration::from_secs(1))
                    .await
                    .unwrap_err();
                use crate::execution::contracts::adapter_supervision::AdapterSupervisionError;
                if limit == 64 {
                    assert!(matches!(&error, AdapterSupervisionError::Process(message)
                        if message == "adapter stdout ended before a JSONL frame terminator"));
                } else {
                    assert!(
                        matches!(&error, AdapterSupervisionError::StdoutFrameLimit { actual, limit }
                        if *limit == 4 && *actual > 4)
                    );
                }
                assert!(!error.to_string().contains("private-frame-canary"));
                let evidence = process
                    .observer()
                    .wait_terminal(Duration::from_secs(1))
                    .await
                    .unwrap();
                assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
                assert_eq!(fake.commands().len(), 1);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn pending_prepared_protocol_drop_refuses_late_start_on_held_attach() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: Vec::new(),
                stderr: b"diag".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                "http://keyless.example/v1".into(),
            )
            .unwrap();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone());
            let opener = opened
                .task
                .prepare_external_driver(prepared, &trial, &opened.admission)
                .unwrap();
            assert!(opener.keyless_endpoint() == Some(&endpoint));
            assert_eq!(opener.identity(), &opened.task.identity());
            assert!(opener.deadline().remaining().is_ok());
            assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
            assert!(fake.commands().is_empty());
            fake.hold_attach(true);
            let admission = deadline(&clock);
            let mut pending = Box::pin(opener.open(&admission));
            tokio::select! {
                biased;
                _ = &mut pending => panic!("held attach completed"),
                _ = async { for _ in 0..32 { tokio::task::yield_now().await; } } => {},
            }
            assert!(opened.task.has_live_command());
            let original = opened.task.active_session().unwrap();
            let id = original.command_id().to_owned();
            drop(pending);
            fake.hold_attach(false);
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
            assert!(
                fake.commands().is_empty(),
                "canceled opening launched after attach released"
            );
            assert_eq!(opened.task.active_session().unwrap().command_id(), id);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn prepared_protocol_busy_refusal_never_stops_previous_slot() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: Vec::new(),
                stderr: b"diag".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                "http://keyless.example/v1".into(),
            )
            .unwrap();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone());
            let opener = opened
                .task
                .prepare_external_driver(prepared, &trial, &opened.admission)
                .unwrap();
            assert!(opener.keyless_endpoint() == Some(&endpoint));
            assert_eq!(opener.identity(), &opened.task.identity());
            assert!(opener.deadline().remaining().is_ok());
            assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
            assert!(fake.commands().is_empty());
            let (_, mut original) = opener.open(&deadline(&clock)).await.unwrap();
            let id = original.command_id().to_owned();
            let second = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap();
            let second = opened
                .task
                .prepare_external_driver(second, &trial, &opened.admission)
                .unwrap();
            // Below capacity a second open is ADMITTED: the concurrent pool
            // holds independent driver commands. The admission must never stop,
            // replace or replay the previously retained slot.
            let (_driver, mut admitted) = second.open(&deadline(&clock)).await.unwrap();
            assert_eq!(
                original.observe(Duration::ZERO).await.unwrap().state,
                CommandState::Running
            );
            assert!(
                opened
                    .task
                    .active_sessions()
                    .iter()
                    .any(|session| session.command_id() == id),
                "the original slot survives a concurrent open"
            );
            assert_eq!(fake.stops(), 0);
            // Settling the admitted command leaves the original running.
            let settled = admitted.settle(Duration::from_secs(1)).await.unwrap();
            assert!(matches!(
                settled.state(),
                CommandState::Settled {
                    cause: SettlementCause::Cancelled,
                    ..
                }
            ));
            assert_eq!(
                original.observe(Duration::ZERO).await.unwrap().state,
                CommandState::Running
            );
            assert_eq!(fake.stops(), 1);
            // The busy refusal survives only at the pool's capacity: fill the
            // remaining live slots, then the next open is refused without
            // stopping the previous slot.
            let mut extras = Vec::new();
            for _ in 1..MAX_PARALLEL_TOOL_CALLS {
                let prepared = TerminalV1ExternalDriverFactory
                    .prepare(&imported.package, &trial)
                    .unwrap();
                let prepared = opened
                    .task
                    .prepare_external_driver(prepared, &trial, &opened.admission)
                    .unwrap();
                let (_driver, session) = prepared.open(&deadline(&clock)).await.unwrap();
                extras.push(session);
            }
            assert!(!opened.task.has_command_capacity());
            let refused = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap();
            let refused = opened
                .task
                .prepare_external_driver(refused, &trial, &opened.admission)
                .unwrap();
            assert!(matches!(
                refused.open(&deadline(&clock)).await,
                Err(TaskRuntimeError::Busy)
            ));
            assert_eq!(
                original.observe(Duration::ZERO).await.unwrap().state,
                CommandState::Running
            );
            assert_eq!(fake.stops(), 1);
            for mut extra in extras {
                extra.settle(Duration::from_secs(1)).await.unwrap();
            }
            assert_eq!(fake.stops(), MAX_PARALLEL_TOOL_CALLS);
            fake.release();
            original.close_stdin(Duration::from_secs(1)).await.unwrap();
            let proof = original
                .wait_terminal(Duration::from_secs(1))
                .await
                .unwrap();
            assert_eq!(proof.state(), CommandState::Exited { exit_code: 0 });
            assert_eq!(
                fake.commands().len(),
                MAX_PARALLEL_TOOL_CALLS + 1,
                "each admitted open launched exactly its own command"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn pending_prepared_protocol_preserves_no_start_expiry_after_recovery_begins() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_agent_protocol_support(true);
            fake.push_command(FakeCommand {
                stdout: Vec::new(),
                stderr: b"diag".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let sim = Rc::new(SimClock::new());
            let stepping = Rc::new(OverdueClock {
                inner: sim.clone(),
                armed: Cell::new(0),
                injected: Cell::new(false),
                jump_ns: 10,
            });
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), stepping.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let (imported, trial) = external_authorization_fixture();
            let endpoint = crate::model::wire::package::KeylessExternalDriverEndpoint::parse(
                "http://keyless.example/v1".into(),
            )
            .unwrap();
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(&imported.package, &trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone());
            let opener = opened
                .task
                .prepare_external_driver(prepared, &trial, &opened.admission)
                .unwrap();
            assert!(opener.keyless_endpoint() == Some(&endpoint));
            assert_eq!(opener.identity(), &opened.task.identity());
            assert!(opener.deadline().remaining().is_ok());
            assert_eq!(opener.deadlines().operation(), Duration::from_secs(30));
            assert!(fake.commands().is_empty());
            fake.hold_attach(true);
            let admission = deadline(&clock);
            let mut pending = Box::pin(opener.open(&admission));
            tokio::select! {
                biased;
                _ = &mut pending => panic!("held attach completed"),
                _ = async { for _ in 0..32 { tokio::task::yield_now().await; } } => {},
            }
            assert!(opened.task.has_live_command());
            let original = opened.task.active_session().unwrap();
            let id = original.command_id().to_owned();
            sim.advance_to(30_000_000_000);
            tokio::select! {
                biased;
                _ = &mut pending => panic!("recovery completed before attach released"),
                _ = async { for _ in 0..32 { tokio::task::yield_now().await; } } => {},
            }
            fake.hold_attach(false);
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
            assert!(matches!(
                pending.await,
                Err(TaskRuntimeError::Deadline) | Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(fake.commands().is_empty());
            assert_eq!(opened.task.active_session().unwrap().command_id(), id);
            assert_eq!(fake.stops(), 0);
            assert!(matches!(
                opened
                    .task
                    .active_session()
                    .unwrap()
                    .observe(Duration::ZERO)
                    .await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}
