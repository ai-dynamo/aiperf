// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original framed-control custody, not real filesystem or installed SDK proof.

use super::*;
use crate::execution::task_runtime::{
    TaskCaptureError, TaskRuntime, test_support::PrivateRootBoundary,
};
use std::future::Future;

fn request(task: &TaskRuntime, leaf: &str) -> InstallRequest {
    let context = task.command_context().unwrap();
    InstallRequest {
        root: format!("/tmp/{leaf}"),
        uid: context.uid,
        gid: context.gid,
        members: vec![TransferMember {
            path: "secrets/auth".into(),
            kind: MemberKind::File,
            mode: 0o600,
            length: 18,
            sha256: Sha256::digest(b"private-credential").into(),
        }],
        replace_directories: vec![],
    }
}

fn payload() -> super::super::LocalReader {
    Box::new(io::Cursor::new(b"private-credential".to_vec()))
}

async fn refuses_verifier(task: &TaskRuntime, clock: &Rc<dyn Clock>) {
    let command = task
        .command(CommandPurpose::Verifier, vec!["verify".into()])
        .unwrap();
    assert!(matches!(
        task.start(command, &deadline(clock)).await,
        Err(TaskRuntimeError::Uncertain)
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn quiescence_settles_dropped_preparation_without_starting_a_cli() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (reached, release) = fake.pause_private_root(PrivateRootBoundary::BeforeReady);
            let bound = deadline(&clock);
            let pending = opened.task.prepare_private_root(
                request(&opened.task, "quiescing-ready"),
                payload(),
                &bound,
            );
            reached.await.unwrap();
            drop(pending);
            let cleanup = deadline(&clock);
            let mut closing = Box::pin(opened.task.quiesce_agent(&cleanup));
            std::future::poll_fn(|cx| {
                assert!(closing.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            refuses_verifier(&opened.task, &clock).await;
            release.send(()).unwrap();
            let q = closing.await.unwrap();
            refuses_verifier(&opened.task, &clock).await;
            opened
                .task
                .retire_private_resources(&q, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            assert!(fake.commands().is_empty());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn dropped_before_ready_keeps_original_operation_until_guard_retires_once() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let (reached, release) = fake.pause_private_root(PrivateRootBoundary::BeforeReady);
            let bound = deadline(&clock);
            let pending = opened.task.prepare_private_root(
                request(&opened.task, "before-ready"),
                payload(),
                &bound,
            );
            reached.await.unwrap();
            assert_eq!(fake.installs().len(), 1);
            let attached = fake.attachments();
            drop(pending);
            assert!(opened.task.has_live_command());
            let task = opened.task.clone();
            let mut closing = Box::pin(opened.guard.close());
            std::future::poll_fn(|cx| {
                assert!(
                    closing.as_mut().poll(cx).is_pending(),
                    "close cannot claim a pending root retired"
                );
                Poll::Ready(())
            })
            .await;
            task.wait_lifecycle_close_for_test().await;
            assert_eq!(fake.private_root_retirements(), 0);
            release.send(()).unwrap();
            closing.await.unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            assert_eq!(
                fake.attachments(),
                attached,
                "cleanup uses the same original stream"
            );
            assert_eq!(fake.deletes(), 1);
            assert!(
                fake.commands().is_empty(),
                "no CLI outcome or verifier is manufactured"
            );
            assert!(matches!(
                task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn dropped_ready_handle_and_retirement_observer_keep_one_original_retire() {
    tokio::task::LocalSet::new().run_until(async {
        let fake = FakeMechanism::new();
        let (opened, reaper, clock) = open(&fake).await;
        opened.task.activate_agent(None).unwrap();
        let mut root = opened.task.prepare_private_root(request(&opened.task, "after-ready"), payload(), &deadline(&clock)).await.unwrap();
        let attached = fake.attachments();
        let q = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
        assert!(matches!(
            opened.task.archive_private_root(&mut root, vec![".".into()], &deadline(&clock)).await,
            Err(TaskCaptureError::Runtime(TaskRuntimeError::Admission))
        ));
        drop(root);
        refuses_verifier(&opened.task, &clock).await;
        let (reached, release) = fake.pause_private_root(PrivateRootBoundary::Retirement);
        let bound = deadline(&clock);
        let mut retirement = Box::pin(opened.task.retire_private_resources(&q, &bound));
        tokio::select! {
            result = &mut retirement => panic!("retirement completed before its actual acknowledgment: {result:?}"),
            reached = reached => reached.unwrap(),
        }
        drop(retirement);
        assert_eq!(fake.private_root_retirements(), 1);
        refuses_verifier(&opened.task, &clock).await;
        release.send(()).unwrap();
        opened.task.retire_private_resources(&q, &deadline(&clock)).await.unwrap();
        assert_eq!(fake.private_root_retirements(), 1);
        assert_eq!(fake.attachments(), attached);
        let command = opened.task.command(CommandPurpose::Verifier, vec!["verify".into()]).unwrap();
        let mut verifier = opened.task.start(command, &deadline(&clock)).await.unwrap();
        assert_eq!(verifier.observe(Duration::from_secs(2)).await.unwrap().state, CommandState::Exited { exit_code: 0 });
        assert_eq!(fake.commands().len(), 1);
        assert_eq!(fake.commands()[0].purpose, CommandPurpose::Verifier);
        opened.guard.close().await.unwrap();
        assert_eq!(fake.private_root_retirements(), 1);
        reaper.drain().await;
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn retirement_ack_without_original_helper_success_never_admits_verifier() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "failed-status"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let q = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            drop(root);
            fake.set_status_success(false);
            assert_eq!(
                opened
                    .task
                    .retire_private_resources(&q, &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Transport)
            );
            refuses_verifier(&opened.task, &clock).await;
            assert_eq!(fake.private_root_retirements(), 1);
            assert!(opened.guard.close().await.is_err());
            assert_eq!(fake.private_root_retirements(), 1);
            assert_eq!(
                fake.deletes(),
                1,
                "root uncertainty does not abandon backend cleanup"
            );
            assert!(fake.commands().is_empty());
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_root_stamp_does_not_follow_adopted_live_task_identity() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "original-stamp"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let original = root.identity().clone();
            let attached = fake.attachments();
            fake.recreate_unretired();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["after-recreate".into()])
                .unwrap();
            let mut command = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                command.observe(Duration::from_secs(2)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_ne!(opened.task.identity(), original);
            assert_eq!(root.identity(), &original);
            let q = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            drop(root);
            refuses_verifier(&opened.task, &clock).await;
            opened
                .task
                .retire_private_resources(&q, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            assert_eq!(
                fake.attachments(),
                attached + 1,
                "only the genuine new Agent command opened another helper"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn close_during_archive_keeps_complete_frame_for_original_root_retirement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let mut root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "archive-close"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            fake.set_export_file(
                "/tmp/archive-close/history".into(),
                b"native history".to_vec(),
            );
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let (reached, release) =
                fake.pause_private_root(PrivateRootBoundary::ArchiveCompletion);
            let cleanup = deadline(&clock);
            let mut archive =
                opened
                    .task
                    .archive_private_root(&mut root, vec!["history".into()], &cleanup);
            tokio::select! {
                _ = &mut archive => panic!("archive completed before protected response"),
                result = reached => result.unwrap(),
            }
            let attached = fake.attachments();
            let mut closing = Box::pin(opened.guard.close());
            std::future::poll_fn(|cx| {
                assert!(closing.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            opened.task.wait_lifecycle_close_for_test().await;
            assert!(matches!(
                opened.task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            release.send(()).unwrap();
            let (archived, closed) = tokio::join!(archive, closing);
            assert!(matches!(
                archived,
                Err(TaskCaptureError::Runtime(TaskRuntimeError::Closed))
            ));
            closed.unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            assert_eq!(fake.attachments(), attached);
            assert_eq!(fake.deletes(), 1);
            assert!(fake.commands().is_empty());
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn retired_path_can_be_exclusively_prepared_in_an_actual_later_window() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "same-path"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let q = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened
                .task
                .retire_private_root(root, &deadline(&clock))
                .await
                .unwrap();
            let actor = opened
                .windows
                .advance(
                    q,
                    crate::execution::task_runtime::TaskWindowInputs::default(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let root = actor
                .prepare_private_root(request(&actor, "same-path"), payload(), &deadline(&clock))
                .await
                .unwrap();
            let q = actor.quiesce_agent(&deadline(&clock)).await.unwrap();
            actor
                .retire_private_root(root, &deadline(&clock))
                .await
                .unwrap();
            actor
                .validate_quiesced_resources(&q, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(fake.installs().len(), 2, "audit history is retained");
            assert_eq!(fake.private_root_retirements(), 2);
            assert!(fake.commands().is_empty());
            opened.guard.close().await.unwrap();
            assert_eq!(fake.deletes(), 1);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn active_path_collision_never_creates_a_second_root_handle() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "occupied"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert!(
                opened
                    .task
                    .prepare_private_root(
                        request(&opened.task, "occupied"),
                        payload(),
                        &deadline(&clock)
                    )
                    .await
                    .is_err()
            );
            assert_eq!(fake.installs().len(), 1);
            assert_eq!(fake.private_root_retirements(), 0);
            assert!(fake.commands().is_empty());
            // The failed second stream proves no qualified cleanup for itself.
            assert!(opened.guard.close().await.is_err());
            assert_eq!(fake.private_root_retirements(), 1);
            assert_eq!(fake.deletes(), 1);
            drop(root);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn recreate_during_attachment_sends_no_private_install_or_root_capability() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            fake.recreate_on_next_attach(true);
            assert!(matches!(
                opened
                    .task
                    .prepare_private_root(
                        request(&opened.task, "attach-race"),
                        payload(),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Identity)
            ));
            assert!(fake.installs().is_empty());
            assert_eq!(fake.private_root_retirements(), 0);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            assert_eq!(fake.deletes(), 1);
            assert!(fake.commands().is_empty());
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn live_root_qualifies_bootstrap_and_full_cli_output_after_handle_drop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) =
                open_spec_clock(&fake, &spec(), Rc::new(SimClock::new())).await;
            opened.task.activate_agent(None).unwrap();
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "bound-live"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["bootstrap".into()])
                .unwrap();
            let mut bootstrap = opened
                .task
                .start_with_private_root(&root, command, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(
                bootstrap
                    .observe(Duration::from_secs(2))
                    .await
                    .unwrap()
                    .state,
                CommandState::Exited { exit_code: 0 }
            );
            fake.push_command(FakeCommand {
                stdout: b"actual-cli".to_vec(),
                stderr: b"actual-stderr".to_vec(),
                exit_code: 127,
                ..Default::default()
            });
            #[cfg(not(unix))]
            {
                let command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["cli".into()])
                    .unwrap();
                assert!(matches!(
                    opened
                        .task
                        .start_agent_output_with_private_root(&root, command, &deadline(&clock))
                        .await,
                    Err(TaskRuntimeError::Unsupported)
                ));
                assert_eq!(
                    fake.commands().len(),
                    1,
                    "unsupported capture cannot admit a CLI"
                );
            }
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["cli".into()])
                .unwrap();
            let admission = deadline(&clock);
            #[cfg(unix)]
            let pending = opened
                .task
                .start_agent_output_with_private_root(&root, command, &admission);
            #[cfg(not(unix))]
            let pending = opened
                .task
                .start_with_private_root(&root, command, &admission);
            drop(root);
            let mut cli = pending.await.unwrap();
            assert_eq!(
                cli.observe(Duration::from_secs(2)).await.unwrap().state,
                CommandState::Exited { exit_code: 127 }
            );
            #[cfg(unix)]
            {
                let spool = cli.take_output_spool().await.unwrap();
                assert!(spool.includes_stderr() && spool.is_complete());
                assert_eq!(spool.length(), 23);
                assert_eq!(
                    spool.sha256(),
                    <[u8; 32]>::from(Sha256::digest(b"actual-cliactual-stderr"))
                );
            }
            assert_eq!(fake.commands().len(), 2);
            opened.guard.close().await.unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn root_qualified_commands_refuse_recreate_before_or_during_attach_without_start() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for during_attach in [false, true] {
                for captures_output in [false, true] {
                    let fake = FakeMechanism::new();
                    let (opened, reaper, clock) =
                        open_spec_clock(&fake, &spec(), Rc::new(SimClock::new())).await;
                    opened.task.activate_agent(None).unwrap();
                    let root = opened
                        .task
                        .prepare_private_root(
                            request(&opened.task, "bound-stale"),
                            payload(),
                            &deadline(&clock),
                        )
                        .await
                        .unwrap();
                    let original = root.identity().clone();
                    let attachments = fake.attachments();
                    if during_attach {
                        fake.recreate_on_next_attach(false);
                    } else {
                        fake.recreate_unretired();
                    }
                    let command = opened
                        .task
                        .command(CommandPurpose::Agent, vec!["stale-cli".into()])
                        .unwrap();
                    let admission = deadline(&clock);
                    let pending = if captures_output {
                        opened
                            .task
                            .start_agent_output_with_private_root(&root, command, &admission)
                    } else {
                        opened
                            .task
                            .start_with_private_root(&root, command, &admission)
                    };
                    #[cfg(not(unix))]
                    if captures_output {
                        assert!(matches!(pending.await, Err(TaskRuntimeError::Unsupported)));
                        assert_eq!(opened.task.identity(), original);
                        assert_eq!(fake.attachments(), attachments);
                        assert!(fake.commands().is_empty());
                        opened.guard.close().await.unwrap();
                        assert_eq!(fake.private_root_retirements(), 1);
                        reaper.drain().await;
                        continue;
                    }
                    // Registration is synchronous: neither observation nor handle drop
                    // can turn the same retained record into an unbound command.
                    let mut session = opened.task.active_session().unwrap();
                    drop(pending);
                    drop(root);
                    assert_eq!(
                        session.observe(Duration::from_secs(2)).await.err(),
                        Some(TaskRuntimeError::Identity)
                    );
                    assert_ne!(opened.task.identity(), original);
                    assert_eq!(fake.attachments(), attachments + usize::from(during_attach));
                    assert!(fake.commands().is_empty());
                    opened.guard.close().await.unwrap();
                    assert_eq!(fake.private_root_retirements(), 1);
                    reaper.drain().await;
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn recreation_after_real_bootstrap_refuses_cli_but_keeps_generic_recreate_admission() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) =
                open_spec_clock(&fake, &spec(), Rc::new(SimClock::new())).await;
            opened.task.activate_agent(None).unwrap();
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "bound-between"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["bootstrap".into()])
                .unwrap();
            let mut bootstrap = opened
                .task
                .start_with_private_root(&root, command, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(
                bootstrap
                    .observe(Duration::from_secs(2))
                    .await
                    .unwrap()
                    .state,
                CommandState::Exited { exit_code: 0 }
            );
            fake.recreate_unretired();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["stale-cli".into()])
                .unwrap();
            assert!(matches!(
                opened
                    .task
                    .start_with_private_root(&root, command, &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Identity)
            ));
            #[cfg(unix)]
            {
                let command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["stale-cli".into()])
                    .unwrap();
                assert!(matches!(
                    opened
                        .task
                        .start_agent_output_with_private_root(&root, command, &deadline(&clock))
                        .await,
                    Err(TaskRuntimeError::Identity)
                ));
            }
            assert_eq!(fake.commands().len(), 1);
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["unbound".into()])
                .unwrap();
            let mut generic = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                generic.observe(Duration::from_secs(2)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(fake.commands().len(), 2);
            assert_eq!(fake.commands()[1].argv, ["unbound"]);
            opened.guard.close().await.unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn root_qualified_terminal_cannot_adopt_successor_identity() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) =
                open_spec_clock(&fake, &spec(), Rc::new(SimClock::new())).await;
            opened.task.activate_agent(None).unwrap();
            let root = opened
                .task
                .prepare_private_root(
                    request(&opened.task, "bound-terminal"),
                    payload(),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["actual-cli".into()])
                .unwrap();
            let admission = deadline(&clock);
            #[cfg(unix)]
            let pending = opened
                .task
                .start_agent_output_with_private_root(&root, command, &admission);
            #[cfg(not(unix))]
            let pending = opened
                .task
                .start_with_private_root(&root, command, &admission);
            let mut cli = pending.await.unwrap();
            fake.recreate_unretired();
            fake.release();
            assert_eq!(
                cli.observe(Duration::from_secs(2)).await.err(),
                Some(TaskRuntimeError::Identity)
            );
            #[cfg(unix)]
            assert!(cli.take_output_spool().await.is_err());
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn completed_original_root_helper_never_authorizes_a_command_or_retirement() {
    tokio::task::LocalSet::new().run_until(async {
        for is_success in [false, true] {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), Rc::new(SimClock::new())).await;
            opened.task.activate_agent(None).unwrap();
            let mut transport = transfer_transport(&[(FrameKind::PrivateRootReady, Vec::new())]);
            let (complete, completed) = tokio::sync::oneshot::channel();
            transport.completion = Box::pin(async move {
                completed.await.map_err(|_| TaskRuntimeError::Transport)?;
                Ok(HelperExit { is_success })
            });
            fake.set_next_transport(transport);
            let root = opened.task.prepare_private_root(request(&opened.task, "dead-root-helper"), payload(), &deadline(&clock)).await.unwrap();
            // Successful preparation first proves actual Ready with a live helper.
            // Only then does this original completion become independently ready.
            complete.send(()).unwrap();
            let command = opened.task.command(CommandPurpose::Agent, vec!["stale-cli".into()]).unwrap();
            let error = if is_success { TaskRuntimeError::Uncertain } else { TaskRuntimeError::Transport };
            assert!(matches!(opened.task.start_with_private_root(&root, command, &deadline(&clock)).await, Err(actual) if actual == error));
            let command = opened.task.command(CommandPurpose::Agent, vec!["stale-cli".into()]).unwrap();
            assert!(matches!(opened.task.start_agent_output_with_private_root(&root, command, &deadline(&clock)).await, Err(TaskRuntimeError::Uncertain)));
            assert!(opened.guard.close().await.is_err());
            assert_eq!(fake.private_root_retirements(), 0);
            assert_eq!(fake.deletes(), 1);
            assert!(fake.commands().is_empty());
            reaper.drain().await;
        }
    }).await;
}
