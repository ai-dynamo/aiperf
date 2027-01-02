// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Natural disposition waits retain the original command and never request Stop.

use super::*;

#[tokio::test(flavor = "current_thread")]
async fn timeout_and_canceled_wait_preserve_generation_until_natural_exit() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["driver".into()])
                .unwrap();
            let session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let id = session.command_id().to_owned();
            assert!(matches!(
                session.wait_terminal(Duration::ZERO).await,
                Err(TaskRuntimeError::Deadline)
            ));
            tokio::select! {
                biased;
                _ = session.wait_terminal(Duration::from_secs(60)) => panic!("live command completed"),
                _ = tokio::task::yield_now() => {},
            }
            drop(session);
            assert!(opened.task.has_live_command());
            assert_eq!(fake.stops(), 0);
            let original = opened.task.active_session().unwrap();
            assert_eq!(original.command_id(), id);
            fake.release();
            let evidence = original.wait_terminal(Duration::from_secs(1)).await.unwrap();
            assert_eq!(evidence.command_id(), id);
            assert_eq!(evidence.identity(), &opened.task.identity());
            assert_eq!(evidence.state(), CommandState::Exited { exit_code: 0 });
            assert!(matches!(opened.task.validate_agent_protocol_settlement(evidence).await, Err(TaskRuntimeError::Admission)));
            assert!(!opened.task.has_live_command());
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            assert_eq!(fake.stops(), 0);
            assert_eq!(fake.commands().len(), 1);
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
                fake.push_command(FakeCommand {
                    omit_terminal,
                    ..Default::default()
                });
                fake.set_status_success(omit_terminal);
                let (opened, reaper, clock) = open(&fake).await;
                let command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["driver".into()])
                    .unwrap();
                let _ = opened.task.start(command, &deadline(&clock)).await;
                let session = opened.task.active_session().unwrap();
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
async fn close_interrupts_natural_wait_without_fabricating_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["driver".into()])
                .unwrap();
            let session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let (waited, closed) = tokio::join!(
                session.wait_terminal(Duration::from_secs(60)),
                opened.guard.close(),
            );
            assert!(matches!(waited, Err(TaskRuntimeError::Closed)));
            closed.unwrap();
            assert_eq!(fake.stops(), 0);
            reaper.drain().await;
        })
        .await;
}
