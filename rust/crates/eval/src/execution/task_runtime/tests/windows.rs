// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original physical custody with permanently retired execution-window handles.

use super::*;

#[tokio::test(flavor = "current_thread")]
async fn successive_windows_keep_one_resource_and_retire_all_old_admission() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            let first = opened.task.clone();
            let stale_command = first
                .command(CommandPurpose::Harness, vec!["old".into()])
                .unwrap();
            first
                .set_agent_environment(BTreeMap::from([(
                    "FIRST_STEP".into(),
                    SecretValue::new("first-value"),
                )]))
                .unwrap();
            first.activate_agent(None).unwrap();
            let command = first
                .command(CommandPurpose::Agent, vec!["first".into()])
                .unwrap();
            let mut original = first.start(command, &deadline(&clock)).await.unwrap();
            original.observe(Duration::from_secs(1)).await.unwrap();
            let original_id = original.command_id().to_owned();
            let boundary = first.quiesce_agent(&deadline(&clock)).await.unwrap();
            let second = opened
                .windows
                .advance(
                    boundary,
                    crate::execution::task_runtime::TaskWindowInputs::default(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(first.identity(), second.identity());
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 0);
            assert!(first.active_session().is_none());
            assert!(second.active_session().is_none());
            assert_eq!(first.activate_agent(None), Err(TaskRuntimeError::Closed));
            assert!(matches!(
                first.start(stale_command, &deadline(&clock)).await,
                Err(TaskRuntimeError::Closed)
            ));
            assert_eq!(
                first.set_agent_environment(BTreeMap::new()),
                Err(TaskRuntimeError::Closed)
            );
            let attaches = fake.attachments();
            assert!(matches!(
                first.resolve_user("0", &deadline(&clock)).await,
                Err(TaskRuntimeError::Phase | TaskRuntimeError::Closed)
            ));
            assert_eq!(fake.attachments(), attaches);
            second
                .set_agent_environment(BTreeMap::from([(
                    "SECOND_STEP".into(),
                    SecretValue::new("second-value"),
                )]))
                .unwrap();
            second.activate_agent(None).unwrap();
            assert_eq!(
                second.activate_agent(None),
                Err(TaskRuntimeError::AlreadyActivated)
            );
            let command = second
                .command(CommandPurpose::Agent, vec!["second".into()])
                .unwrap();
            let mut later = second.start(command, &deadline(&clock)).await.unwrap();
            later.observe(Duration::from_secs(1)).await.unwrap();
            assert_ne!(later.command_id(), original_id);
            assert_eq!(original.command_id(), original_id);
            assert!(matches!(
                original.observe(Duration::ZERO).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            ));
            assert!(first.active_session().is_none());
            let commands = fake.commands();
            assert_eq!(commands.len(), 2);
            assert_eq!(
                commands[0]
                    .environment
                    .get("FIRST_STEP")
                    .map(String::as_str),
                Some("first-value")
            );
            assert!(!commands[1].environment.contains_key("FIRST_STEP"));
            assert_eq!(
                commands[1]
                    .environment
                    .get("SECOND_STEP")
                    .map(String::as_str),
                Some("second-value")
            );
            second.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            assert!(matches!(
                second.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            reaper.drain().await;
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unactivated_window_boundary_is_live_view_bound_and_pending_verifier_keeps_the_slot() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            let other_fake = FakeMechanism::new();
            let (other, other_reaper, _) = open(&other_fake).await;
            assert!(fake.commands().is_empty());
            assert!(other_fake.commands().is_empty());
            let foreign = other.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            assert_eq!(foreign.identity(), &opened.task.identity());
            assert!(matches!(
                opened
                    .windows
                    .advance(
                        foreign,
                        crate::execution::task_runtime::TaskWindowInputs::default(),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Identity)
            ));
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let repeated = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Verifier, vec!["verify".into()])
                .unwrap();
            let mut verifier = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert!(matches!(
                opened
                    .windows
                    .advance(
                        boundary,
                        crate::execution::task_runtime::TaskWindowInputs::default(),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Busy)
            ));
            assert!(opened.task.command_context().is_ok());
            verifier.settle(Duration::from_secs(1)).await.unwrap();
            let next = opened
                .windows
                .advance(
                    repeated,
                    crate::execution::task_runtime::TaskWindowInputs::default(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(next.identity(), opened.task.identity());
            assert_eq!(fake.commands().len(), 1);
            assert_eq!(fake.deletes(), 0);
            next.activate_agent(None).unwrap();
            assert!(matches!(
                opened.task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            opened.guard.close().await.unwrap();
            other.guard.close().await.unwrap();
            reaper.drain().await;
            other_reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn changed_identity_cannot_reopen_a_quiesced_window() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            fake.replace_generation();
            let attaches = fake.attachments();
            assert!(matches!(
                opened
                    .windows
                    .advance(
                        boundary,
                        crate::execution::task_runtime::TaskWindowInputs::default(),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Identity)
            ));
            assert_eq!(
                opened.task.activate_agent(None),
                Err(TaskRuntimeError::Closed)
            );
            assert!(opened.task.active_session().is_none());
            assert_eq!(fake.attachments(), attaches);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn canceled_advance_retires_admission_but_keeps_original_cleanup() {
    use std::future::Future;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let repeated = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            fake.hold_inspect(true);
            let before = fake.inspections();
            let limit = deadline(&clock);
            let mut advance = Box::pin(opened.windows.advance(
                boundary,
                crate::execution::task_runtime::TaskWindowInputs::default(),
                &limit,
            ));
            assert!(
                std::future::poll_fn(|cx| Poll::Ready(advance.as_mut().poll(cx).is_pending()))
                    .await
            );
            assert_eq!(fake.inspections(), before + 1);
            assert!(matches!(
                opened.task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            assert_eq!(fake.deletes(), 0);
            drop(advance);
            fake.hold_inspect(false);
            assert!(matches!(
                opened
                    .windows
                    .advance(
                        repeated,
                        crate::execution::task_runtime::TaskWindowInputs::default(),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Closed)
            ));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn advance_observes_original_deadline_and_close_during_identity_wait() {
    use std::future::Future;
    tokio::task::LocalSet::new()
        .run_until(async {
            for close_during_wait in [false, true] {
                let fake = FakeMechanism::new();
                let simulated = Rc::new(SimClock::new());
                let (mut opened, reaper, clock) =
                    open_spec_clock(&fake, &spec(), simulated.clone()).await;
                let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
                fake.hold_inspect(true);
                let limit = deadline(&clock);
                let mut advance = Box::pin(opened.windows.advance(
                    boundary,
                    crate::execution::task_runtime::TaskWindowInputs::default(),
                    &limit,
                ));
                assert!(
                    std::future::poll_fn(|cx| Poll::Ready(advance.as_mut().poll(cx).is_pending()))
                        .await
                );
                if close_during_wait {
                    opened.guard.close().await.unwrap();
                    fake.hold_inspect(false);
                    assert!(matches!(advance.await, Err(TaskRuntimeError::Closed)));
                } else {
                    simulated.advance_to(2_000_000_001);
                    assert!(matches!(advance.await, Err(TaskRuntimeError::Deadline)));
                    fake.hold_inspect(false);
                    opened.guard.close().await.unwrap();
                }
                assert!(matches!(
                    opened.task.command_context(),
                    Err(TaskRuntimeError::Closed)
                ));
                reaper.drain().await;
                assert_eq!(fake.creates(), 1);
                assert_eq!(fake.deletes(), 1);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn window_provenance_is_snapshotted_without_extending_old_history() {
    use aiperf_core::model::exchange::redact::PersistenceSecrets;
    use aiperf_core::model::exchange::redact::SecretValues;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            let old_scope = PersistenceSecrets::new(SecretValues::default());
            opened
                .task
                .bind_persistence_secrets(old_scope.clone())
                .unwrap();
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("old-private")])
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            fake.push_command(FakeCommand {
                stdout: b"old-private next-private".to_vec(),
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["first".into()])
                .unwrap();
            let mut original = opened.task.start(command, &deadline(&clock)).await.unwrap();
            original.observe(Duration::from_secs(1)).await.unwrap();
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let next = opened
                .windows
                .advance(
                    boundary,
                    crate::execution::task_runtime::TaskWindowInputs::default(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(
                next.admit_semantic_output(),
                Err(TaskRuntimeError::Admission)
            );
            let new_scope = PersistenceSecrets::new(SecretValues::default());
            next.bind_persistence_secrets(new_scope.clone()).unwrap();
            next.retain_diagnostic_redactions(&[SecretValue::new("next-private")])
                .unwrap();
            assert_eq!(
                old_scope.snapshot().unwrap().redact_bytes(b"next-private"),
                b"next-private"
            );
            assert_eq!(
                original
                    .observe_diagnostic(Duration::ZERO)
                    .await
                    .unwrap()
                    .stdout,
                b"[REDACTED] next-private"
            );
            assert_eq!(
                new_scope
                    .snapshot()
                    .unwrap()
                    .redact_bytes(b"old-private next-private"),
                b"[REDACTED:env-sourced] [REDACTED:env-sourced]"
            );
            next.activate_agent(None).unwrap();
            next.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}
