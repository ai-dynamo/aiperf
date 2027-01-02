// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Selected command contexts over one original resource, without overlay inheritance.

use super::*;
use crate::execution::task_runtime::{
    TaskContextRequest, TaskHomePolicy, TaskUserResolution, TaskWindowInputs,
};

#[tokio::test(flavor = "current_thread")]
async fn selected_users_cwd_home_and_delivery_reach_actual_successor_commands() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let image_environment = BTreeMap::from([
                ("IMAGE_ONLY".into(), "image-value".into()),
                ("SHARED".into(), "image-default".into()),
            ]);
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::BackendDefault,
                cwd: "/image".into(),
                environment: image_environment.clone(),
                home_policy: TaskHomePolicy::ResolvedUserDefault,
            });
            let first_overlay = BTreeMap::from([
                ("FIRST_ONLY".into(), "first-value".into()),
                ("SHARED".into(), "first-override".into()),
                ("HOME".into(), "/first-home".into()),
            ]);
            let mut first_spec = spec();
            first_spec.workdir = "/first".into();
            first_spec.environment = first_overlay;
            first_spec
                .secret_environment
                .insert("OLD_PROVIDER".into(), SecretValue::new("old-control"));
            let (mut opened, reaper, clock) = open_spec(&fake, &first_spec).await;
            let first = opened.task.clone();
            first.activate_agent(None).unwrap();
            fake.push_command(FakeCommand {
                stdout: b"old-control next-control public-carrier".to_vec(),
                ..Default::default()
            });
            let command = first
                .command(CommandPurpose::Agent, vec!["first".into()])
                .unwrap();
            let mut old = first.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                old.observe(Duration::from_secs(1)).await.unwrap().stdout,
                b"[REDACTED] next-control public-carrier"
            );
            let boundary = first.quiesce_agent(&deadline(&clock)).await.unwrap();
            let second = opened
                .windows
                .advance(
                    boundary,
                    TaskWindowInputs {
                        user: Some("alice".into()),
                        cwd: Some("/second".into()),
                        environment: BTreeMap::from([
                            ("SECOND_ONLY".into(), "second-value".into()),
                            ("SHARED".into(), "second-override".into()),
                        ]),
                        agent_secret_environment: BTreeMap::from([
                            ("NEW_PROVIDER".into(), SecretValue::new("next-control")),
                            ("PUBLIC_CARRIER".into(), SecretValue::new("public-carrier")),
                        ]),
                        control_redactions: vec![SecretValue::new("next-control")],
                    },
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let context = second.command_context().unwrap();
            assert_eq!((context.uid, context.gid), (1000, 1000));
            assert_eq!(context.cwd, "/second");
            assert_eq!(context.environment["HOME"], "/home/proofuser");
            assert_eq!(context.environment["SHARED"], "second-override");
            assert_eq!(context.environment["IMAGE_ONLY"], "image-value");
            assert!(!context.environment.contains_key("FIRST_ONLY"));
            assert!(!context.environment.contains_key("SHELL"));
            let command = second
                .command(CommandPurpose::Harness, vec!["harness".into()])
                .unwrap();
            second
                .start(command, &deadline(&clock))
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            second.activate_agent(None).unwrap();
            fake.push_command(FakeCommand {
                stdout: b"old-control next-control public-carrier".to_vec(),
                ..Default::default()
            });
            let command = second
                .command(CommandPurpose::Agent, vec!["second".into()])
                .unwrap();
            let mut current = second.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                current
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap()
                    .stdout,
                b"[REDACTED] [REDACTED] public-carrier"
            );
            assert_eq!(
                old.observe(Duration::ZERO).await.unwrap().stdout,
                b"[REDACTED] next-control public-carrier"
            );
            let commands = fake.commands();
            assert_eq!(commands.len(), 3);
            assert_eq!((commands[0].uid, commands[0].gid), (0, 0));
            assert_eq!(commands[0].cwd, "/first");
            assert_eq!(commands[0].environment["OLD_PROVIDER"], "old-control");
            assert!(!commands[1].environment.contains_key("NEW_PROVIDER"));
            assert!(!commands[1].environment.contains_key("PUBLIC_CARRIER"));
            assert_eq!((commands[2].uid, commands[2].gid), (1000, 1000));
            assert_eq!(commands[2].cwd, "/second");
            assert!(!commands[2].environment.contains_key("OLD_PROVIDER"));
            assert!(!commands[2].environment.contains_key("FIRST_ONLY"));
            assert_eq!(commands[2].environment["NEW_PROVIDER"], "next-control");
            assert_eq!(commands[2].environment["PUBLIC_CARRIER"], "public-carrier");
            let boundary = second.quiesce_agent(&deadline(&clock)).await.unwrap();
            let third = opened
                .windows
                .advance(boundary, TaskWindowInputs::default(), &deadline(&clock))
                .await
                .unwrap();
            let context = third.command_context().unwrap();
            assert_eq!((context.uid, context.gid), (0, 0));
            assert_eq!(context.cwd, "/image");
            assert_eq!(context.environment["HOME"], "/root");
            assert_eq!(context.environment["SHARED"], "image-default");
            assert!(!context.environment.contains_key("SECOND_ONLY"));
            third.activate_agent(None).unwrap();
            let command = third
                .command(CommandPurpose::Agent, vec!["third".into()])
                .unwrap();
            third
                .start(command, &deadline(&clock))
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            let commands = fake.commands();
            assert!(!commands[3].environment.contains_key("OLD_PROVIDER"));
            assert!(!commands[3].environment.contains_key("NEW_PROVIDER"));
            assert!(!commands[3].environment.contains_key("PUBLIC_CARRIER"));
            assert!(matches!(
                first.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            assert!(matches!(
                second.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            assert_eq!(fake.creates(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn malformed_selected_inputs_have_no_effects_or_retirement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let retry = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let inspections = fake.inspections();
            let attachments = fake.attachments();
            let inputs = TaskWindowInputs {
                cwd: Some("/bad\0path".into()),
                ..Default::default()
            };
            assert!(matches!(
                opened
                    .windows
                    .advance(boundary, inputs, &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Admission)
            ));
            assert_eq!(fake.inspections(), inspections);
            assert_eq!(fake.attachments(), attachments);
            assert!(opened.task.command_context().is_ok());
            opened
                .windows
                .advance(retry, TaskWindowInputs::default(), &deadline(&clock))
                .await
                .unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn canceled_context_resolution_retains_transfer_custody_without_a_successor() {
    use std::future::Future;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (mut opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let attachments = fake.attachments();
            fake.hold_attach(true);
            let limit = deadline(&clock);
            let mut advance = Box::pin(opened.windows.advance(
                boundary,
                TaskWindowInputs::default(),
                &limit,
            ));
            assert!(
                std::future::poll_fn(|cx| Poll::Ready(advance.as_mut().poll(cx).is_pending()))
                    .await
            );
            for _ in 0..100 {
                if fake.attachments() > attachments {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(fake.attachments(), attachments + 1);
            assert!(opened.task.has_live_command());
            assert!(matches!(
                opened.task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            drop(advance);
            assert!(opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            fake.hold_attach(false);
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn base_lookup_expiry_never_starts_a_late_resolver() {
    use std::future::Future;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let (mut opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let boundary = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let attachments = fake.attachments();
            fake.hold_context(true);
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            let mut advance = Box::pin(opened.windows.advance(
                boundary,
                TaskWindowInputs::default(),
                &limit,
            ));
            assert!(
                std::future::poll_fn(|cx| Poll::Ready(advance.as_mut().poll(cx).is_pending()))
                    .await
            );
            for _ in 0..100 {
                if fake.contexts() > 0 {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(fake.contexts(), 1);
            assert_eq!(fake.attachments(), attachments);
            assert!(opened.task.has_live_command());
            assert!(matches!(
                opened.task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            sim.advance_to(1_000_000_000);
            assert!(matches!(advance.await, Err(TaskRuntimeError::Deadline)));
            fake.hold_context(false);
            for _ in 0..100 {
                if !opened.task.has_live_command() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(!opened.task.has_live_command());
            assert_eq!(
                fake.attachments(),
                attachments,
                "expiry prevents a late Resolve"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
        })
        .await;
}
