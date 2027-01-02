// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Focused proofs through the real factory and state machines over raw fake bytes.

#[path = "tests/compose_images.rs"]
mod compose_images;
#[path = "tests/deadlines.rs"]
mod deadlines;
#[cfg(unix)]
#[path = "tests/native_restore.rs"]
mod native_restore;
#[path = "tests/private_root_custody.rs"]
mod private_root_custody;
#[path = "tests/protocol_session.rs"]
mod protocol_session;
#[cfg(target_os = "linux")]
#[path = "../../../command-authority/operations.rs"]
mod raw_helper_operations;
#[path = "tests/spool.rs"]
mod spool;
#[path = "tests/terminal_wait.rs"]
mod terminal_wait;
#[path = "tests/window_context.rs"]
mod window_context;
#[path = "tests/windows.rs"]
mod windows;

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    io,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, Waker},
    time::Duration,
};

use crate::model::wire::task::protocol::{
    self as task_protocol, CommandPurpose, CommandRequest, ExportRequest, FrameKind,
    InstallRequest, MemberKind, StartedIdentity, TransferMember,
};
use crate::model::wire::task::runtime::{
    CommandState, HelperExit, HelperMode, SettlementCause, TaskRole, TaskRuntimeError,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim_body;
use aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec, SecretValue,
};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, ReadBuf};

use super::{
    EvalTaskFactory, HelperTransport, OpenTaskBudget, OpenedTask, OrphanSweepBounds,
    TaskAdmissionRequest, TaskMechanism, TaskMechanismSource,
    test_support::{FakeCommand, FakeMechanism},
};
use crate::execution::Deadline;

fn spec() -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: "sha256:fake-image".into(),
        workdir: "/work".into(),
        environment: BTreeMap::new(),
        secret_environment: BTreeMap::new(),
        network_lease: "none".into(),
        user: Some("0".into()),
        cpus: None,
        memory_bytes: None,
        workspace: None,
    }
}
async fn open(fake: &FakeMechanism) -> (OpenedTask, Rc<EnvironmentReaper>, Rc<dyn Clock>) {
    open_spec(fake, &spec()).await
}
async fn open_spec(
    fake: &FakeMechanism,
    spec: &ResolvedEnvironmentSpec,
) -> (OpenedTask, Rc<EnvironmentReaper>, Rc<dyn Clock>) {
    open_spec_clock(fake, spec, Rc::new(SimClock::new())).await
}
async fn open_spec_clock(
    fake: &FakeMechanism,
    spec: &ResolvedEnvironmentSpec,
    clock: Rc<dyn Clock>,
) -> (OpenedTask, Rc<EnvironmentReaper>, Rc<dyn Clock>) {
    open_spec_role(fake, spec, clock, TaskRole::Agent).await
}
async fn open_spec_role(
    fake: &FakeMechanism,
    spec: &ResolvedEnvironmentSpec,
    clock: Rc<dyn Clock>,
    role: TaskRole,
) -> (OpenedTask, Rc<EnvironmentReaper>, Rc<dyn Clock>) {
    let reaper = EnvironmentReaper::new(clock.clone(), 16, 1_000_000_000);
    let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
    let label = EnvLabel::new("task-runtime-test").unwrap();
    let prepared = factory
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec,
            label: &label,
            task_id: "execution-agent",
            execution: None,
            role,
        })
        .unwrap();
    let provision = Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
    let opened = factory
        .open_task(
            &prepared,
            EnvironmentOpenContext {
                reaper: &reaper,
                clock: &clock,
                label: &label,
                agent_deadline: None,
            },
            OpenTaskBudget::CurrentV1(provision.clone()),
        )
        .await
        .unwrap();
    (opened, reaper, clock)
}
fn deadline(clock: &Rc<dyn Clock>) -> Deadline {
    Deadline::from_timeout(clock.clone(), Duration::from_secs(2))
}

#[tokio::test(flavor = "current_thread")]
async fn path_protections_delegate_with_the_readiness_identity() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, _clock) = open(&fake).await;
            let task = opened.task;
            // The scripted fake's explicit empty inventory, answered for the
            // exact readiness-admitted identity the runtime retained.
            let protections = task.path_protections().unwrap();
            assert_eq!(
                protections,
                crate::model::wire::task::runtime::TaskPathProtections::scripted_fake()
            );
            drop(task);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn phase_activation_is_one_shot_and_quiescence_permanent() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let task = opened.task;
            let agent = task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            assert!(matches!(
                task.start(agent, &deadline(&clock)).await,
                Err(TaskRuntimeError::Phase)
            ));
            task.activate_agent(None).unwrap();
            assert_eq!(
                task.activate_agent(None),
                Err(TaskRuntimeError::AlreadyActivated)
            );
            let harness = task
                .command(CommandPurpose::Harness, vec!["true".into()])
                .unwrap();
            assert!(matches!(
                task.start(harness, &deadline(&clock)).await,
                Err(TaskRuntimeError::Phase)
            ));
            let barrier = task.quiesce_agent(&deadline(&clock)).await.unwrap();
            assert_eq!(barrier.identity(), &task.identity());
            assert_eq!(
                task.activate_agent(None),
                Err(TaskRuntimeError::AlreadyActivated)
            );
            let verifier = task
                .command(CommandPurpose::Verifier, vec!["true".into()])
                .unwrap();
            let mut session = task.start(verifier, &deadline(&clock)).await.unwrap();
            assert!(matches!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            ));
            opened.guard.close().await.unwrap();
            assert!(matches!(
                task.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn observation_timeout_retains_same_command_and_normal_exit_never_stops() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                is_held: true,
                stdout: b"daemon started".to_vec(),
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(
                    CommandPurpose::Agent,
                    vec!["service".into(), "start".into()],
                )
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let id = session.command_id().to_owned();
            assert_eq!(
                session.observe(Duration::ZERO).await.unwrap().state,
                CommandState::Running
            );
            assert!(opened.task.has_live_command());
            drop(session);
            let mut original = opened.task.active_session().unwrap();
            assert_eq!(original.command_id(), id);
            fake.release();
            let observed = original.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(observed.stdout, b"daemon started");
            assert_eq!(observed.state, CommandState::Exited { exit_code: 0 });
            assert!(!opened.task.has_live_command());
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            assert_eq!(
                fake.stops(),
                0,
                "normal completion must release detached task-lifetime services"
            );
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[test]
fn canceled_start_keeps_slot_and_exact_stop_custody() {
    let timeline = Rc::new(SimClock::new());
    drive_sim_body(timeline.clone(), async {
        let fake = FakeMechanism::new();
        fake.hold_attach(true);
        fake.push_command(FakeCommand {
            is_held: true,
            ..Default::default()
        });
        let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), timeline.clone()).await;
        opened.task.activate_agent(None).unwrap();
        let command = opened
            .task
            .command(CommandPurpose::Agent, vec!["sleep".into(), "100".into()])
            .unwrap();
        let limit = deadline(&clock);
        let pending = opened.task.start(command.clone(), &limit);
        drop(pending);
        assert!(opened.task.has_live_command());
        let id = opened
            .task
            .active_session()
            .unwrap()
            .command_id()
            .to_owned();
        // Below capacity the canceled reservation does not refuse an
        // independent Agent command: the second start is admitted. An
        // expired lifetime fails its driver before the held attach, so it
        // never sends a Start and the held attach still belongs to the
        // original.
        let mut extra = command;
        extra.lifetime = Some(Duration::ZERO);
        assert!(matches!(
            opened.task.start(extra, &limit).await,
            Err(TaskRuntimeError::NotStartedDeadline)
        ));
        assert!(opened.task.has_live_command());
        fake.hold_attach(false);
        let mut original = opened
            .task
            .active_sessions()
            .into_iter()
            .find(|session| session.command_id() == id)
            .unwrap();
        assert_eq!(
            original
                .observe(Duration::from_millis(5))
                .await
                .unwrap()
                .state,
            CommandState::Running
        );
        let proof = original.settle(Duration::from_secs(1)).await.unwrap();
        assert!(matches!(
            proof.state(),
            CommandState::Settled {
                cause: SettlementCause::Cancelled,
                ..
            }
        ));
        assert_eq!(fake.commands().len(), 1);
        assert_eq!(fake.stops(), 1);
        assert_eq!(timeline.now_ns(), 5_000_000);
        opened.guard.close().await.unwrap();
        reaper.drain().await;
    });
}

#[tokio::test(flavor = "current_thread")]
async fn create_deadline_cancels_held_create_and_releases_pending_open() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.hold_create(true);
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            let spec = spec();
            let label = EnvLabel::new("create-deadline").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "create-deadline-agent",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let mut open = Box::pin(factory.open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                    clock.clone(),
                    Duration::from_secs(1),
                )),
            ));
            tokio::select! {
                _ = &mut open => panic!("held create returned before its deadline"),
                _ = async {
                    while fake.creates() == 0 {
                        tokio::task::yield_now().await;
                    }
                } => {},
            }

            sim.advance_to(1_000_000_000);
            assert!(matches!(open.await, Err(TaskRuntimeError::Uncertain)));
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn ready_route_create_deadline_is_ambiguous_not_exhausted_admission() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.hold_create(true);
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            let spec = spec();
            let label = EnvLabel::new("ready-create-deadline").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "ready-create-deadline-agent",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let mut open = Box::pin(factory.open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::ReadyV2 {
                    admission_wait: Deadline::from_timeout(clock.clone(), Duration::from_secs(1)),
                    provision_timeout: Duration::from_secs(60),
                },
            ));
            tokio::select! {
                _ = &mut open => panic!("held create returned before its deadline"),
                _ = async {
                    while fake.creates() == 0 {
                        tokio::task::yield_now().await;
                    }
                } => {},
            }

            sim.advance_to(1_000_000_000);
            // A stalled provider create is an ambiguous outcome cleaned up exactly,
            // not proof that placement capacity was exhausted.
            let outcome = open.await;
            assert!(
                matches!(
                    outcome,
                    Err(TaskRuntimeError::Transport | TaskRuntimeError::Uncertain)
                ),
                "{:?}",
                outcome.err()
            );
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn canceled_open_reaper_drain_waits_for_create_and_single_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.hold_create(true);
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            let spec = spec();
            let label = EnvLabel::new("pending-open").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "pending-agent",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let provision = deadline(&clock);
            let open = factory.open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::CurrentV1(provision.clone()),
            );
            let mut open = open;
            tokio::select! {
                _ = &mut open => panic!("held create returned"),
                _ = async {
                    while fake.creates() == 0 {
                        tokio::task::yield_now().await;
                    }
                } => {},
            }
            drop(open);
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 0);
            let mut drain = Box::pin(reaper.drain());
            tokio::select! {
                _ = &mut drain => panic!("ambiguous in-flight create lost custody"),
                _ = tokio::task::yield_now() => {},
            }
            fake.hold_create(false);
            drain.await;
            assert_eq!(fake.deletes(), 1);
            let deleted = fake.deleted_targets();
            assert_eq!(deleted[0].generation, "fake-generation-1");
            assert_eq!(deleted[0].task_id, "pending-agent");
            assert_eq!(fake.contexts(), 0);
            assert_eq!(fake.attachments(), 0);
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}

#[test]
fn abandoned_open_cleans_pending_stages_without_waiting_for_phase_deadlines() {
    use super::{TaskContextRequest, TaskHomePolicy, TaskUserResolution};
    for stage in ["not_polled", "admission", "readiness", "context", "resolve"] {
        let sim = Rc::new(SimClock::new());
        drive_sim_body(sim.clone(), async {
            let fake = FakeMechanism::new();
            match stage {
                "admission" => fake.set_readiness(false, false),
                "readiness" => fake.set_readiness(true, false),
                "context" => {
                    fake.set_command_context_base(TaskContextRequest {
                        user: TaskUserResolution::Lookup("0".into()),
                        cwd: "/work".into(),
                        environment: BTreeMap::new(),
                        home_policy: TaskHomePolicy::Preserve,
                    });
                    fake.hold_context(true);
                }
                "resolve" => {
                    fake.set_command_context_base(TaskContextRequest {
                        user: TaskUserResolution::Lookup("0".into()),
                        cwd: "/work".into(),
                        environment: BTreeMap::new(),
                        home_policy: TaskHomePolicy::Preserve,
                    });
                    fake.hold_attach(true);
                }
                _ => {}
            }
            let clock: Rc<dyn Clock> = sim.clone();
            let started = clock.now_ns();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
            let spec = spec();
            let label = EnvLabel::new("abandoned-open").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "abandoned-agent",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let mut open = factory.open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::ReadyV2 {
                    admission_wait: Deadline::from_timeout(clock.clone(), Duration::from_secs(600)),
                    provision_timeout: Duration::from_secs(600),
                },
            );
            if stage != "not_polled" {
                tokio::select! {
                    _ = &mut open => panic!("pending {stage} returned"),
                    _ = async {
                        while match stage {
                            "context" => fake.contexts() == 0,
                            "resolve" => fake.attachments() == 0,
                            _ => fake.creates() == 0,
                        } {
                            tokio::task::yield_now().await;
                        }
                    } => {},
                }
            }
            let before = (fake.inspections(), fake.contexts(), fake.attachments());
            drop(open);
            // A lost wakeup deadlocks simulation or advances a phase timer;
            // neither can satisfy the unchanged-time assertion below.
            reaper.drain().await;
            assert_eq!(
                clock.now_ns(),
                started,
                "{stage} waited for a phase deadline"
            );
            assert_eq!(
                (fake.inspections(), fake.contexts(), fake.attachments()),
                before,
                "abandoned {stage} continued admission"
            );
            assert_eq!(fake.creates(), usize::from(stage != "not_polled"));
            assert_eq!(fake.deletes(), usize::from(stage != "not_polled"));
            for target in fake.deleted_targets() {
                assert_eq!(target.task_id, "abandoned-agent");
                assert_eq!(target.generation, "fake-generation-1");
            }
            assert!(fake.commands().is_empty());
            assert!(fake.installs().is_empty());
            assert_eq!(reaper.leaked_environments(), 0);
        });
    }
}

#[tokio::test(flavor = "current_thread")]
async fn missing_terminal_cannot_release_slot_or_mint_quiescence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            // Without proven settlement or a followed restart transition, the
            // failed command's lineage is unproven: the slot stays fenced and
            // no freeze barrier is minted over a possibly-live remote lineage.
            assert!(opened.task.has_live_command());
            assert!(opened.task.quiesce_agent(&deadline(&clock)).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn valid_terminal_without_successful_transport_status_is_uncertain() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.set_status_success(false);
            let (opened, reaper, clock) = open(&fake).await;
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap_err(),
                TaskRuntimeError::Transport
            );
            // A refused status without a proven restart keeps the failed
            // command's lineage fenced.
            assert!(opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn attachment_generation_change_refuses_start_and_freeze() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.hold_attach(true);
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let limit = deadline(&clock);
            let pending = opened.task.start(command, &limit);
            tokio::task::yield_now().await;
            fake.replace_generation();
            fake.hold_attach(false);
            assert!(matches!(pending.await, Err(TaskRuntimeError::Identity)));
            assert!(fake.commands().is_empty());
            assert!(opened.task.quiesce_agent(&limit).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restarted_generation_rebinds_and_only_the_mid_restart_command_fails() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let identity = opened.task.identity();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            // The container restarts (same generation, moved start) and is
            // transiently down: the command admitted in that window fails
            // without identity loss and without attaching to the container.
            fake.restart();
            fake.set_readiness(true, false);
            let attachments = fake.attachments();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            assert!(matches!(
                opened.task.start(command, &deadline(&clock)).await,
                Err(TaskRuntimeError::Transport)
            ));
            assert_eq!(fake.attachments(), attachments);
            assert!(!opened.task.has_live_command());
            // The restart settled: the next command re-binds the same
            // generation and runs, and quiescence follows the re-bind.
            fake.set_readiness(true, true);
            fake.push_command(FakeCommand {
                stdout: b"after-restart".into(),
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let observed = session.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(observed.state, CommandState::Exited { exit_code: 0 });
            assert_eq!(observed.stdout, b"after-restart");
            assert_eq!(opened.task.identity(), identity);
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn non_retired_recreate_never_releases_the_failed_lineage_fence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            assert!(opened.task.has_live_command());
            // A recreate whose old generation still runs is followed (the
            // target re-resolves) but never proves the failed lineage dead:
            // the fence stays and no freeze barrier is minted.
            fake.recreate_unretired();
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert_ne!(
                opened.task.identity().generation,
                "fake-generation-1",
                "the followed recreate re-bound the identity"
            );
            assert!(opened.task.has_live_command());
            assert!(opened.task.quiesce_agent(&deadline(&clock)).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn recreated_generation_rebinds_and_only_the_pre_recreate_lineage_dies() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let original = opened.task.identity();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            // A recreate re-resolves the target through the owning authority:
            // the identity gate adopts the new generation and the next command
            // proceeds.
            fake.recreate();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_ne!(opened.task.identity().generation, original.generation);
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(
                fake.deleted_targets()[0].generation,
                "fake-recreation-1",
                "cleanup tracks the followed generation"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unproven_command_death_stays_fenced_until_a_followed_restart_proves_the_lineage_dead() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            // A bare transport death is not proof the remote lineage died:
            // the slot stays fenced, re-proof without a restart transition
            // keeps it, and no freeze barrier is minted over a possibly-live
            // remote command.
            assert!(opened.task.has_live_command());
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert!(opened.task.has_live_command());
            // The fenced record counts as live, but below capacity it does not
            // refuse admission: independent Agent commands still start while
            // the unproven lineage keeps its fence.
            let mut admitted = Vec::new();
            for _ in 1..MAX_PARALLEL_TOOL_CALLS {
                fake.push_command(FakeCommand {
                    is_held: true,
                    ..Default::default()
                });
                let command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["sleep".into(), "100".into()])
                    .unwrap();
                admitted.push(opened.task.start(command, &deadline(&clock)).await.unwrap());
            }
            // Only at the concurrent-command capacity does the pool refuse the
            // next Agent command.
            assert!(!opened.task.has_command_capacity());
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            assert!(matches!(
                opened.task.start(command, &deadline(&clock)).await,
                Err(TaskRuntimeError::Busy)
            ));
            for mut extra in admitted {
                extra.settle(Duration::from_secs(1)).await.unwrap();
            }
            // A followed restart kills the container's processes: the failed
            // command's lineage is proven dead, the slot releases, and
            // quiescence mints.
            fake.restart();
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert!(!opened.task.has_live_command());
            fake.push_command(FakeCommand {
                stdout: b"rebound".into(),
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restart_before_exec_attach_does_not_mark_the_new_generation_helper_dead() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            // The pre-attach inspection observes A; the restart to B lands
            // before the exec attach, so the helper attaches into the live B
            // generation. The post-attach adoption of A->B must not mark the
            // B helper's lineage dead: a transition proves dead only a
            // lineage proven running in the earlier generation.
            let inspections = fake.inspections();
            fake.restart_at_inspection(inspections + 2);
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            assert!(opened.task.has_live_command());
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert!(opened.task.has_live_command());
            assert!(opened.task.quiesce_agent(&deadline(&clock)).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restart_adopted_after_staging_does_not_leak_into_the_next_lineage() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            // The staging helper attaches in A and completes; the staging
            // final inspection adopts A->B; the command itself then attaches
            // fresh in B and is proven there, so no stale death proof may
            // release its fence when it later fails unproven. Inspections:
            // pre-open verify, install pre-check, install post-check
            // (adopts), command post-attach verify.
            let inspections = fake.inspections();
            fake.restart_at_inspection(inspections + 3);
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let install = InstallRequest {
                replace_directories: Vec::new(),
                root: "/work".into(),
                uid: 0,
                gid: 0,
                members: Vec::new(),
            };
            let result = opened
                .task
                .start_staged(
                    command,
                    install,
                    Box::new(std::io::Cursor::new(Vec::new())),
                    &deadline(&clock),
                )
                .await;
            assert!(result.is_err());
            assert!(opened.task.has_live_command());
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert!(opened.task.has_live_command());
            assert!(opened.task.quiesce_agent(&deadline(&clock)).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restart_before_attach_does_not_prove_the_new_commands_lineage_dead() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            // The restart is adopted at the next command's initial identity
            // gate, before any helper attaches: it cannot prove the
            // subsequently launched lineage dead.
            fake.restart();
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            // The unproven failure keeps the fence: no restart was adopted
            // after this command's helper attached.
            assert!(opened.task.has_live_command());
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert!(opened.task.has_live_command());
            assert!(opened.task.quiesce_agent(&deadline(&clock)).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restart_adopted_at_staging_proof_cannot_invalidate_an_unproven_lineage() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            // The container restarts between the install helper's attach and
            // the transfer gate's post-attach inspection. Whether the helper
            // attached into the old or the new generation is unprovable from
            // that adoption alone (the helper was never proven running in an
            // earlier generation), so the adoption must NOT release the
            // lineage fence: the failed write stays fenced and quiescence
            // refuses to mint over a possibly-surviving remote lineage.
            // Inspections: pre-open verify, attach pre-check, then the
            // post-attach check that observes the restart.
            let inspections = fake.inspections();
            fake.restart_at_inspection(inspections + 3);
            let mut transport = transfer_transport(&[]);
            transport.input = Box::new(BrokenSink);
            fake.set_next_transport(transport);
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let install = InstallRequest {
                replace_directories: Vec::new(),
                root: "/work".into(),
                uid: 0,
                gid: 0,
                members: Vec::new(),
            };
            let result = opened
                .task
                .start_staged(
                    command,
                    install,
                    Box::new(std::io::Cursor::new(Vec::new())),
                    &deadline(&clock),
                )
                .await;
            assert!(result.is_err());
            assert!(opened.task.has_live_command());
            fake.push_command(FakeCommand {
                stdout: b"rebound".into(),
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            // The unproven lineage keeps its fence, but below capacity the
            // fence does not refuse admission: an independent Agent command
            // still starts and runs on the proven-live generation.
            let mut rebound = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                rebound.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert!(
                opened.task.has_live_command(),
                "the failed staged lineage stays fenced"
            );
            assert!(opened.task.quiesce_agent(&deadline(&clock)).await.is_err());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn retired_recreate_adopted_at_attach_proof_starts_no_command_and_releases_no_fence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let original = opened.task.identity();
            // A retired recreate lands while the command helper's stream
            // opens: the attach still addresses the snapshot generation, and
            // the attach's own proof is the next inspection, observing the
            // transition. The old helper is dead with its generation: its
            // output stays pending until a write is actually attempted (the
            // sink drops the output's peer, releasing the EOF), so the Start
            // write is causally observed, never masked by an instant EOF.
            let attaches_before = fake.attachments();
            fake.recreate_on_next_attach(true);
            let old_helper_writes = Rc::new(RefCell::new(0usize));
            let (helper_peer, helper_output) = tokio::io::duplex(64);
            let tripped = Rc::new(tokio::sync::Notify::new());
            let mut transport = transfer_transport(&[]);
            transport.input = Box::new(CountingBrokenSink {
                writes: old_helper_writes.clone(),
                peer: Rc::new(RefCell::new(Some(helper_peer))),
                tripped: tripped.clone(),
            });
            transport.output = Box::new(helper_output);
            transport.completion = Box::pin(async move {
                tripped.notified().await;
                Ok(HelperExit { is_success: false })
            });
            fake.set_next_transport(transport);
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            // The helper attached into the snapshot generation, the proof
            // adopted the recreate in that window, and not one byte of Start
            // reached the superseded generation: the command is not
            // attributed to the adopted identity and no lineage fence is
            // needed.
            assert_eq!(fake.helper_modes()[attaches_before], HelperMode::CommandV2);
            assert_eq!(
                fake.attach_generations()[attaches_before],
                original.generation,
                "the command helper attached into the snapshot generation"
            );
            assert_eq!(*old_helper_writes.borrow(), 0);
            assert!(fake.commands().is_empty());
            assert!(!opened.task.has_live_command());
            // The next command re-validates against the adopted generation
            // and runs there without another transition.
            fake.push_command(FakeCommand::default());
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_ne!(opened.task.identity().generation, original.generation);
            assert_eq!(
                fake.commands().len(),
                1,
                "only the adopted-generation command started"
            );
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unretired_recreate_adopted_at_attach_proof_starts_no_command_on_the_old_generation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let original = opened.task.identity();
            // A recreate whose old generation still runs lands in the same
            // attach window. The old helper is genuinely live (the default
            // fake helper answers Start): without the binding guard the
            // command would RUN to completion on the superseded generation
            // while the session's identity evidence tracks the adopted one —
            // the integrity axis, proven by an actual old-generation run.
            let attaches_before = fake.attachments();
            fake.recreate_on_next_attach(false);
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let _ = opened.task.start(command, &deadline(&clock)).await;
            let mut session = opened.task.active_session().unwrap();
            assert!(session.observe(Duration::from_secs(1)).await.is_err());
            assert_eq!(fake.helper_modes()[attaches_before], HelperMode::CommandV2);
            assert_eq!(
                fake.attach_generations()[attaches_before],
                original.generation,
                "the command helper attached into the snapshot generation"
            );
            assert!(
                fake.commands().is_empty(),
                "no Start reached the superseded live generation"
            );
            assert!(!opened.task.has_live_command());
            fake.push_command(FakeCommand::default());
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_ne!(opened.task.identity().generation, original.generation);
            assert_eq!(
                fake.commands().len(),
                1,
                "only the adopted-generation command started"
            );
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn staged_transfer_caught_mid_restart_fails_without_identity_loss() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            // The restart down window lands between the command gate and the
            // staging transfer's own inspection: a same-identity not-ready
            // observation there is a command-local failure, never identity
            // loss.
            let inspections = fake.inspections();
            fake.not_ready_at_inspection(inspections + 2);
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let install = InstallRequest {
                replace_directories: Vec::new(),
                root: "/work".into(),
                uid: 0,
                gid: 0,
                members: Vec::new(),
            };
            let result = opened
                .task
                .start_staged(
                    command,
                    install,
                    Box::new(std::io::Cursor::new(Vec::new())),
                    &deadline(&clock),
                )
                .await;
            assert!(matches!(result, Err(TaskRuntimeError::Transport)));
            // The install never reached the helper: no helper attached, so no
            // restart transition can prove this lineage dead — the slot stays
            // fenced.
            assert!(fake.commands().is_empty());
            assert!(opened.task.has_live_command());
            fake.restart();
            opened
                .task
                .reprove_failed_command(&deadline(&clock))
                .await
                .unwrap();
            assert!(opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

/// Each started command carries its own handle within the exact task
/// generation: session binding, settlement evidence and terminal records key
/// on it, so two commands of one task never share one.
#[tokio::test(flavor = "current_thread")]
async fn each_command_carries_an_independent_handle() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand::default());
            fake.push_command(FakeCommand::default());
            let (opened, reaper, clock) = open(&fake).await;
            for _ in 0..2 {
                let command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["true".into()])
                    .unwrap();
                let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
                assert_eq!(
                    session.observe(Duration::from_secs(1)).await.unwrap().state,
                    CommandState::Exited { exit_code: 0 }
                );
            }
            let handles = fake
                .commands()
                .into_iter()
                .map(|request| {
                    assert_eq!(request.task, "execution-agent");
                    assert!(
                        request.command.len() == 32
                            && request
                                .command
                                .bytes()
                                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                        "{:?}",
                        request.command
                    );
                    request.command
                })
                .collect::<BTreeSet<_>>();
            assert_eq!(handles.len(), 2);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn authored_exit_124_and_137_are_not_deadline_or_cancel() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                exit_code: 124,
                ..Default::default()
            });
            fake.push_command(FakeCommand {
                exit_code: 137,
                ..Default::default()
            });
            let (opened, reaper, clock) = open(&fake).await;
            for code in [124, 137] {
                let command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["exit".into()])
                    .unwrap();
                let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
                assert_eq!(
                    session.observe(Duration::from_secs(1)).await.unwrap().state,
                    CommandState::Exited { exit_code: code }
                );
            }
            assert_eq!(fake.stops(), 0);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[test]
fn authored_lifetime_requires_settlement_and_preserves_deadline_cause() {
    let timeline = Rc::new(SimClock::new());
    drive_sim_body(timeline.clone(), async {
        let fake = FakeMechanism::new();
        fake.push_command(FakeCommand {
            is_held: true,
            ..Default::default()
        });
        let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), timeline.clone()).await;
        opened.task.activate_agent(None).unwrap();
        let mut command = opened
            .task
            .command(CommandPurpose::Agent, vec!["sleep".into()])
            .unwrap();
        command.lifetime = Some(Duration::from_millis(25));
        let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
        assert!(matches!(
            session.observe(Duration::from_secs(1)).await.unwrap().state,
            CommandState::Settled {
                cause: SettlementCause::Deadline,
                ..
            }
        ));
        assert_eq!(fake.stops(), 1);
        assert_eq!(timeline.now_ns(), 25_000_000);
        opened.guard.close().await.unwrap();
        reaper.drain().await;
    });
}

#[tokio::test(flavor = "current_thread")]
async fn semantic_output_with_private_values_requires_a_persistence_owner() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, _) = open(&fake).await;
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("private-task-value")])
                .unwrap();
            assert!(matches!(
                opened.task.admit_semantic_output(),
                Err(TaskRuntimeError::Admission)
            ));
            let bytes = b"public private-task-value";
            assert!(matches!(
                opened
                    .task
                    .retain_tool_output(None, "call", "command", bytes, &[], false),
                Err(TaskRuntimeError::Admission)
            ));
            let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
                aiperf_core::model::exchange::redact::SecretValues::default(),
            );
            opened.task.bind_persistence_secrets(scope.clone()).unwrap();
            opened.task.admit_semantic_output().unwrap();
            assert_eq!(
                opened
                    .task
                    .retain_tool_output(None, "call", "command", bytes, &[], false)
                    .unwrap(),
                bytes
            );
            assert_eq!(
                scope.snapshot().unwrap().redact_bytes(bytes),
                b"public [REDACTED:env-sourced]"
            );
            assert!(fake.commands().is_empty());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn output_retains_head_and_tail_counts_and_redacts_secret() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.push_command(FakeCommand {
                stdout: b"prefix very-secret-value suffix".to_vec(),
                ..Default::default()
            });
            let mut spec = spec();
            spec.secret_environment
                .insert("API_KEY".into(), SecretValue::new("very-secret-value"));
            let (opened, reaper, clock) = open_spec(&fake, &spec).await;
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["echo".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let observed = session.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(observed.stdout, b"prefix [REDACTED] suffix");
            assert_eq!(observed.raw_output_bytes, 31);
            assert!(!format!("{observed:?}").contains("very-secret-value"));
            let mut bytes = vec![b'x'; 600 * 1024];
            bytes[..4].copy_from_slice(b"HEAD");
            bytes[32..49].copy_from_slice(b"very-secret-value");
            let end = bytes.len();
            bytes[end - 49..end - 32].copy_from_slice(b"very-secret-value");
            bytes[end - 4..].copy_from_slice(b"TAIL");
            let persistence = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
                aiperf_core::model::exchange::redact::SecretValues::new([
                    "private-task-value".into()
                ]),
            );
            opened
                .task
                .bind_persistence_secrets(persistence.clone())
                .unwrap();
            fake.push_command(FakeCommand {
                stdout: bytes,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["verbose".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let observed = session.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(observed.raw_output_bytes, 600 * 1024);
            assert!(observed.is_truncated);
            assert!(observed.stdout.starts_with(b"HEAD"));
            assert!(observed.stdout.ends_with(b"TAIL"));
            assert!(!String::from_utf8_lossy(&observed.stdout).contains("very-secret-value"));
            assert!(String::from_utf8_lossy(&observed.stdout).contains("[REDACTED]"));
            persistence
                .retain_tool_output(
                    None,
                    "unaffected",
                    session.command_id(),
                    &observed.stdout,
                    &[],
                )
                .unwrap();
            assert_eq!(
                persistence.request_generation().unwrap(),
                0,
                "no private edge intersection must not create a cut generation"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn diagnostic_task_matches_cannot_expose_overlapping_provider_suffixes() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut input = spec();
            input
                .secret_environment
                .insert("MODEL_KEY".into(), SecretValue::new("bcdef"));
            let (opened, reaper, clock) = open_spec(&fake, &input).await;
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("abc")])
                .unwrap();
            fake.push_command(FakeCommand {
                stdout: b"abcdef".to_vec(),
                ..Default::default()
            });
            let request = opened
                .task
                .command(CommandPurpose::Harness, vec!["probe".into()])
                .unwrap();
            let mut session = opened.task.start(request, &deadline(&clock)).await.unwrap();
            assert_eq!(
                session
                    .observe(Duration::from_secs(1))
                    .await
                    .unwrap()
                    .stdout,
                b"a[REDACTED]"
            );
            assert_eq!(
                session
                    .observe_diagnostic(Duration::ZERO)
                    .await
                    .unwrap()
                    .stdout,
                b"[REDACTED]"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn authored_agent_values_are_live_but_provider_credentials_remain_masked() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut input = spec();
            input
                .secret_environment
                .insert("MODEL_KEY".into(), SecretValue::new("control-canary"));
            let (opened, reaper, clock) = open_spec(&fake, &input).await;
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("task-canary")])
                .unwrap();
            opened
                .task
                .set_agent_environment(BTreeMap::from([
                    ("MODE".into(), SecretValue::new("safe")),
                    ("COUNT".into(), SecretValue::new("1")),
                    ("TASK_SECRET".into(), SecretValue::new("task-canary")),
                    ("MODEL_KEY".into(), SecretValue::new("task-key-override")),
                ]))
                .unwrap();
            let harness = opened
                .task
                .command(CommandPurpose::Harness, vec!["probe".into()])
                .unwrap();
            let mut session = opened.task.start(harness, &deadline(&clock)).await.unwrap();
            session.observe(Duration::from_secs(1)).await.unwrap();
            assert!(!fake.commands()[0].environment.contains_key("MODE"));
            opened.task.activate_agent(None).unwrap();
            assert!(matches!(
                opened.task.set_agent_environment(BTreeMap::new()),
                Err(TaskRuntimeError::Phase)
            ));
            fake.push_command(FakeCommand {
                stdout: b"safe 1 task-canary control-canary".to_vec(),
                stderr: b"safe 1 task-canary control-canary".to_vec(),
                ..Default::default()
            });
            let agent = opened
                .task
                .command(CommandPurpose::Agent, vec!["agent".into()])
                .unwrap();
            let mut session = opened.task.start(agent, &deadline(&clock)).await.unwrap();
            let live = session.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(live.stdout, b"safe 1 task-canary [REDACTED]");
            assert_eq!(live.stderr, live.stdout);
            let diagnostic = session.observe_diagnostic(Duration::ZERO).await.unwrap();
            assert_eq!(diagnostic.stdout, b"safe 1 [REDACTED] [REDACTED]");
            assert_eq!(diagnostic.raw_output_bytes, live.raw_output_bytes);
            assert_eq!(diagnostic.state, live.state);
            let commands = fake.commands();
            assert_eq!(commands[1].environment["MODE"], "safe");
            assert_eq!(commands[1].environment["COUNT"], "1");
            assert_eq!(commands[1].environment["MODEL_KEY"], "control-canary");
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let verifier = opened
                .task
                .command(CommandPurpose::Verifier, vec!["verify".into()])
                .unwrap();
            let mut session = opened
                .task
                .start(verifier, &deadline(&clock))
                .await
                .unwrap();
            session.observe(Duration::from_secs(1)).await.unwrap();
            assert!(!fake.commands()[2].environment.contains_key("MODE"));
            assert!(!fake.commands()[2].environment.contains_key("MODEL_KEY"));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn readiness_environment_is_removed_when_its_scope_drops() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("private-readiness-canary")])
                .unwrap();
            {
                let _scope = opened
                    .task
                    .scope_readiness_environment(BTreeMap::from([(
                        "BASELINE".into(),
                        SecretValue::new("private-readiness-canary"),
                    )]))
                    .unwrap();
                assert!(
                    opened
                        .task
                        .scope_readiness_environment(BTreeMap::new())
                        .is_err()
                );
                fake.push_command(FakeCommand {
                    stdout: b"private-readiness-canary".to_vec(),
                    ..Default::default()
                });
                let command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["probe".into()])
                    .unwrap();
                assert!(!command.environment.contains_key("BASELINE"));
                let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
                assert_eq!(
                    session
                        .observe(Duration::from_secs(1))
                        .await
                        .unwrap()
                        .stdout,
                    b"private-readiness-canary"
                );
                assert_eq!(
                    session
                        .observe_diagnostic(Duration::ZERO)
                        .await
                        .unwrap()
                        .stdout,
                    b"[REDACTED]"
                );
            }
            fake.push_command(FakeCommand::default());
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["baseline".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            session.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(
                fake.commands()[0].environment["BASELINE"],
                "private-readiness-canary"
            );
            assert!(!fake.commands()[1].environment.contains_key("BASELINE"));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn private_verifier_environment_is_scoped_and_output_is_redacted() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open_spec_role(
                &fake,
                &spec(),
                Rc::new(aiperf_core::clock::SimClock::new()),
                TaskRole::Verifier,
            )
            .await;
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("private-verifier-canary")])
                .unwrap();
            opened
                .task
                .set_verifier_environment(BTreeMap::from([(
                    "VERIFY_MODE".into(),
                    SecretValue::new("private-verifier-canary"),
                )]))
                .unwrap();
            for purpose in [CommandPurpose::Harness, CommandPurpose::Verifier] {
                fake.push_command(FakeCommand {
                    stdout: b"private-verifier-canary".to_vec(),
                    ..Default::default()
                });
                let command = opened.task.command(purpose, vec!["true".into()]).unwrap();
                assert!(!command.environment.contains_key("VERIFY_MODE"));
                let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
                let observed = session.observe(Duration::from_secs(1)).await.unwrap();
                assert_eq!(observed.stdout, b"private-verifier-canary");
                let retained = session.observe_diagnostic(Duration::ZERO).await.unwrap();
                assert_eq!(retained.stdout, b"[REDACTED]");
                assert_eq!(retained.raw_output_bytes, observed.raw_output_bytes);
                assert_eq!(retained.state, observed.state);
            }
            let commands = fake.commands();
            assert!(!commands[0].environment.contains_key("VERIFY_MODE"));
            assert_eq!(
                commands[1].environment["VERIFY_MODE"],
                "private-verifier-canary"
            );
            assert!(
                !opened
                    .task
                    .command_context()
                    .unwrap()
                    .environment
                    .contains_key("VERIFY_MODE")
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn atomic_staging_keeps_payload_out_of_argv_and_proves_exact_install() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let bytes = vec![b'a'; 2 * 1024 * 1024];
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            let install = InstallRequest {
                replace_directories: Vec::new(),
                root: "/tmp".into(),
                uid: 0,
                gid: 0,
                members: vec![TransferMember {
                    path: "script".into(),
                    kind: MemberKind::File,
                    mode: 0o600,
                    length: bytes.len() as u64,
                    sha256: digest,
                }],
            };
            let command = opened
                .task
                .command(
                    CommandPurpose::Harness,
                    vec!["/bin/sh".into(), "/tmp/script".into()],
                )
                .unwrap();
            let mut session = opened
                .task
                .start_staged(
                    command,
                    install,
                    Box::new(std::io::Cursor::new(bytes.clone())),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(fake.installs()[0].1, bytes);
            assert_eq!(fake.commands()[0].argv.len(), 2);
            assert!(fake.commands()[0].argv.iter().all(|arg| arg.len() < 100));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

/// A producer that short-reads or digests wrong fails the install promptly
/// with its own error — never a hang masked as the caller's deadline — and the
/// transfer fence holds afterward: no terminal proof, no released slot. The
/// real clock bounds a regression (a Deadline returned only after the full
/// allowance) instead of hanging the suite.
#[tokio::test(flavor = "current_thread")]
async fn install_producer_shortread_or_digest_error_fails_promptly_and_fenced() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (produced, declared) in [
                (b"aa".to_vec(), b"aaaa".to_vec()),
                (b"bbbb".to_vec(), b"aaaa".to_vec()),
            ] {
                let fake = FakeMechanism::new();
                let (opened, reaper, clock) = open(&fake).await;
                let install = InstallRequest {
                    replace_directories: Vec::new(),
                    root: "/tmp".into(),
                    uid: 0,
                    gid: 0,
                    members: vec![TransferMember {
                        path: "payload".into(),
                        kind: MemberKind::File,
                        mode: 0o600,
                        length: declared.len() as u64,
                        sha256: Sha256::digest(&declared).into(),
                    }],
                };
                let result = opened
                    .task
                    .install(
                        install,
                        Box::new(std::io::Cursor::new(produced)),
                        &deadline(&clock),
                    )
                    .await;
                assert_eq!(result.err(), Some(TaskRuntimeError::Protocol));
                assert!(
                    opened.task.has_live_command(),
                    "a failed transfer must stay fenced without terminal proof"
                );
                let retry = InstallRequest {
                    replace_directories: Vec::new(),
                    root: "/tmp".into(),
                    uid: 0,
                    gid: 0,
                    members: vec![],
                };
                assert!(matches!(
                    opened
                        .task
                        .install(
                            retry,
                            Box::new(std::io::Cursor::new(Vec::new())),
                            &deadline(&clock),
                        )
                        .await,
                    Err(TaskRuntimeError::Busy)
                ));
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn expired_admission_and_zero_lifetime_do_not_launch_or_fabricate_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            opened.task.activate_agent(None).unwrap();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            let expired = Deadline::from_timeout(clock.clone(), Duration::ZERO);
            assert!(matches!(
                opened.task.start(command.clone(), &expired).await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(!opened.task.has_live_command());
            let mut command = command;
            command.lifetime = Some(Duration::ZERO);
            assert!(matches!(
                opened.task.start(command, &deadline(&clock)).await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(!opened.task.has_live_command());
            assert!(fake.commands().is_empty());
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let mut session = opened.task.active_session().unwrap();
            assert!(matches!(
                session.settle(Duration::from_secs(1)).await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn guard_close_wakes_a_long_observer_without_a_terminal() {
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
                .command(CommandPurpose::Harness, vec!["sleep".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            let (observed, closed) = tokio::join!(
                session.observe(Duration::from_secs(60)),
                opened.guard.close()
            );
            closed.unwrap();
            assert_eq!(observed.unwrap_err(), TaskRuntimeError::Closed);
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_harness_input_survives_an_unpolled_start_and_observer_drop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["tar".into()])
                .unwrap();
            let (mut producer, input) = tokio::io::duplex(17);
            let admission = deadline(&clock);
            let start = opened
                .task
                .start_harness_with_stdin(command, Box::new(input), &admission);
            assert!(
                opened.task.has_live_command(),
                "registration precedes polling"
            );
            drop(start);
            let mut session = opened.task.active_session().unwrap();
            let observation = session.observe(Duration::from_secs(1));
            drop(observation);
            assert!(opened.task.has_live_command());
            let bytes: Vec<u8> = (0..task_protocol::MAX_FRAME_BYTES + 19)
                .map(|index| (index % 256) as u8)
                .collect();
            producer.write_all(&bytes).await.unwrap();
            producer.shutdown().await.unwrap();
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(fake.command_stdin(), vec![bytes]);
            assert_eq!(fake.stops(), 0);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_harness_immediate_eof_is_successful_without_stdin_data_or_stop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["true".into()])
                .unwrap();
            let mut session = opened
                .task
                .start_harness_with_stdin(command, Box::new(tokio::io::empty()), &deadline(&clock))
                .await
                .unwrap();
            // The fake waits for StdinEof or Stop before emitting terminal proof.
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(fake.command_stdin(), vec![Vec::<u8>::new()]);
            assert_eq!(fake.stops(), 0);
            assert_eq!(
                session
                    .settle(Duration::from_secs(1))
                    .await
                    .unwrap()
                    .state(),
                CommandState::Exited { exit_code: 0 }
            );
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_harness_input_rejects_wrong_purpose_ambiguous_input_and_zero_admission() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["true".into()])
                .unwrap();
            assert!(matches!(
                opened
                    .task
                    .start_harness_with_stdin(
                        command,
                        Box::new(tokio::io::empty()),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Phase)
            ));
            let mut command = opened
                .task
                .command(CommandPurpose::Harness, vec!["tar".into()])
                .unwrap();
            command.stdin = b"ambiguous".to_vec();
            assert!(matches!(
                opened
                    .task
                    .start_harness_with_stdin(
                        command.clone(),
                        Box::new(tokio::io::empty()),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Admission)
            ));
            command.stdin.clear();
            let expired = Deadline::from_timeout(clock.clone(), Duration::ZERO);
            assert!(matches!(
                opened
                    .task
                    .start_harness_with_stdin(command, Box::new(tokio::io::empty()), &expired)
                    .await,
                Err(TaskRuntimeError::NotStartedDeadline)
            ));
            assert!(!opened.task.has_live_command());
            assert!(fake.commands().is_empty());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_harness_pending_input_is_interruptible_by_stop_and_lifetime() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for is_deadline in [false, true] {
                let fake = FakeMechanism::new();
                let sim = Rc::new(SimClock::new());
                let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
                let mut command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["tar".into()])
                    .unwrap();
                if is_deadline {
                    command.lifetime = Some(Duration::from_nanos(50));
                }
                // Keep the producer open without ever making input readable.
                let (_producer, input) = tokio::io::duplex(17);
                let mut session = opened
                    .task
                    .start_harness_with_stdin(command, Box::new(input), &deadline(&clock))
                    .await
                    .unwrap();
                if is_deadline {
                    sim.advance_to(100);
                    assert_eq!(
                        session.observe(Duration::from_secs(1)).await.unwrap_err(),
                        TaskRuntimeError::Transport
                    );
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
                    session.observe(Duration::ZERO).await.unwrap_err(),
                    TaskRuntimeError::Transport
                );
                assert_eq!(fake.stops(), 1);
                assert!(!opened.task.has_live_command());
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

struct FailedHarnessInput;
impl AsyncRead for FailedHarnessInput {
    fn poll_read(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        _: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Poll::Ready(Err(io::ErrorKind::InvalidData.into()))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_harness_read_failure_settles_without_accepting_a_truncated_transfer() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["tar".into()])
                .unwrap();
            let result = opened
                .task
                .start_harness_with_stdin(command, Box::new(FailedHarnessInput), &deadline(&clock))
                .await;
            let mut session = match result {
                Ok(session) => session,
                Err(error) => {
                    assert_eq!(error, TaskRuntimeError::Transport);
                    opened.task.active_session().unwrap()
                }
            };
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap_err(),
                TaskRuntimeError::Transport
            );
            assert_eq!(
                session
                    .settle(Duration::from_secs(1))
                    .await
                    .unwrap()
                    .state(),
                CommandState::Settled {
                    exit_code: 137,
                    cause: SettlementCause::Cancelled
                }
            );
            assert_eq!(fake.stops(), 1);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn streamed_harness_premature_protected_exit_zero_cannot_waive_missing_input() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let state = Rc::new(RefCell::new(ReadyCommand::default()));
            fake.set_next_transport(ready_transport(
                state.clone(),
                None,
                Box::pin(async { Ok(HelperExit { is_success: true }) }),
            ));
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["true".into()])
                .unwrap();
            let (_producer, input) = tokio::io::duplex(17);
            let result = opened
                .task
                .start_harness_with_stdin(command, Box::new(input), &deadline(&clock))
                .await;
            let mut session = match result {
                Ok(session) => session,
                Err(error) => {
                    assert_eq!(error, TaskRuntimeError::Transport);
                    opened.task.active_session().unwrap()
                }
            };
            assert_eq!(
                session.observe(Duration::from_secs(1)).await.unwrap_err(),
                TaskRuntimeError::Transport
            );
            assert_eq!(
                session
                    .settle(Duration::from_secs(1))
                    .await
                    .unwrap()
                    .state(),
                CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(state.borrow().eof, 0);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

// Unlike duplex streams, this reader never cooperatively yields between frames.
// Bound its fallback so a starvation regression fails instead of hanging the test.
#[derive(Default)]
struct ReadyCommand {
    request: Option<CommandRequest>,
    reader: Option<Waker>,
    stops: usize,
    stdin: Vec<u8>,
    eof: usize,
    frames: usize,
    is_finished: bool,
    fail_stop: bool,
    terminal_stdout: Option<Vec<u8>>,
    is_stdin_held: bool,
    is_stdin_partial: bool,
    writer: Option<Waker>,
    is_input_dropped: bool,
}
struct ReadyInput(Rc<RefCell<ReadyCommand>>);
impl AsyncWrite for ReadyInput {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut state = self.0.borrow_mut();
        if state.is_stdin_partial {
            if state.is_stdin_held {
                state.writer = Some(cx.waker().clone());
                return Poll::Pending;
            }
            state.stdin.extend_from_slice(bytes);
            state.is_stdin_partial = false;
            if let Some(waker) = state.reader.take() {
                waker.wake();
            }
            return Poll::Ready(Ok(bytes.len()));
        }
        let (kind, _) =
            task_protocol::decode_header(bytes[..task_protocol::HEADER_BYTES].try_into().unwrap())
                .unwrap();
        let payload = &bytes[task_protocol::HEADER_BYTES..];
        match kind {
            FrameKind::Start => state.request = Some(CommandRequest::decode(payload).unwrap()),
            FrameKind::Stdin if state.is_stdin_held && !payload.is_empty() => {
                state.stdin.push(payload[0]);
                state.is_stdin_partial = payload.len() > 1;
                if let Some(waker) = state.reader.take() {
                    waker.wake();
                }
                return Poll::Ready(Ok(task_protocol::HEADER_BYTES + 1));
            }
            FrameKind::Stdin => state.stdin.extend_from_slice(payload),
            FrameKind::StdinEof => state.eof += 1,
            FrameKind::Stop => {
                state.stops += 1;
                if state.fail_stop {
                    return Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()));
                }
            }
            _ => panic!("unexpected command input"),
        }
        if let Some(waker) = state.reader.take() {
            waker.wake();
        }
        Poll::Ready(Ok(bytes.len()))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}
impl Drop for ReadyInput {
    fn drop(&mut self) {
        self.0.borrow_mut().is_input_dropped = true;
    }
}

struct ReadyOutput {
    state: Rc<RefCell<ReadyCommand>>,
    current: io::Cursor<Vec<u8>>,
    clock: Option<Rc<SimClock>>,
}
impl AsyncRead for ReadyOutput {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.current.position() as usize == self.current.get_ref().len() {
            let bytes = {
                let mut state = self.state.borrow_mut();
                let Some(request) = state.request.as_ref() else {
                    state.reader = Some(cx.waker().clone());
                    return Poll::Pending;
                };
                if state.is_finished {
                    return Poll::Ready(Ok(()));
                }
                let (kind, payload) = if state.frames == 0 {
                    let started = StartedIdentity {
                        task: request.task.clone(),
                        command: request.command.clone(),
                        supervisor_pid: 10,
                        supervisor_start: 100,
                        leader_pid: 11,
                        leader_start: 101,
                    };
                    (FrameKind::Started, started.encode().unwrap())
                } else if state.terminal_stdout.is_some() {
                    if state.stdin.is_empty() {
                        state.reader = Some(cx.waker().clone());
                        return Poll::Pending;
                    }
                    (FrameKind::Stdout, state.terminal_stdout.take().unwrap())
                } else if let Some(clock) = self.clock.as_ref()
                    && state.stops == 0
                    && state.frames < 10_000
                {
                    clock.advance_to(100);
                    (FrameKind::Stdout, b"still ready".to_vec())
                } else {
                    state.is_finished = true;
                    (
                        if state.stops > 0 {
                            FrameKind::Settled
                        } else {
                            FrameKind::Exited
                        },
                        0u32.to_be_bytes().to_vec(),
                    )
                };
                state.frames += 1;
                let mut bytes = Vec::new();
                task_protocol::write_frame(&mut bytes, kind, &payload).unwrap();
                bytes
            };
            self.current = io::Cursor::new(bytes);
        }
        Pin::new(&mut self.current).poll_read(cx, buffer)
    }
}
fn ready_transport(
    state: Rc<RefCell<ReadyCommand>>,
    clock: Option<Rc<SimClock>>,
    completion: super::LocalBoxFuture<'static, Result<HelperExit, TaskRuntimeError>>,
) -> HelperTransport {
    HelperTransport {
        input: Box::new(ReadyInput(state.clone())),
        output: Box::new(ReadyOutput {
            state,
            current: io::Cursor::new(Vec::new()),
            clock,
        }),
        stderr: Box::new(tokio::io::empty()),
        completion,
        custody: Box::new(()),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn always_ready_output_cannot_starve_injected_deadline_or_stop_writer() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            let state = Rc::new(RefCell::new(ReadyCommand::default()));
            fake.set_next_transport(ready_transport(
                state.clone(),
                Some(sim),
                Box::pin(async { Ok(HelperExit { is_success: true }) }),
            ));
            let mut command = opened
                .task
                .command(CommandPurpose::Harness, vec!["yes".into()])
                .unwrap();
            command.lifetime = Some(Duration::from_nanos(50));
            command.stdin = vec![b'x'; task_protocol::MAX_FRAME_BYTES + 1];
            let mut session = opened
                .task
                .start(command.clone(), &deadline(&clock))
                .await
                .unwrap();
            assert!(matches!(
                session.observe(Duration::from_secs(1)).await.unwrap().state,
                CommandState::Settled {
                    cause: SettlementCause::Deadline,
                    ..
                }
            ));
            {
                let state = state.borrow();
                assert_eq!(state.stops, 1);
                assert!(
                    state.frames < 10_000,
                    "reader ran to fallback without servicing Stop"
                );
                assert_eq!(state.stdin, command.stdin);
                assert_eq!(state.eof, 1, "initial input retains explicit wire EOF");
            }
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn guard_close_interrupts_always_ready_output_without_fabricating_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            let state = Rc::new(RefCell::new(ReadyCommand::default()));
            fake.set_next_transport(ready_transport(
                state.clone(),
                Some(sim),
                Box::pin(async { Ok(HelperExit { is_success: true }) }),
            ));
            let command = opened
                .task
                .command(CommandPurpose::Harness, vec!["yes".into()])
                .unwrap();
            let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            assert_eq!(
                session.observe(Duration::ZERO).await.unwrap_err(),
                TaskRuntimeError::Closed
            );
            assert!(
                state.borrow().frames < 10_000,
                "close was starved until synthetic output ended"
            );
            assert!(
                !state.borrow().is_finished,
                "close must not manufacture terminal proof"
            );
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn late_stop_epipe_cannot_revoke_terminal_but_missing_status_stays_fenced() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for is_success in [true, false] {
                let fake = FakeMechanism::new();
                let (opened, reaper, clock) = open(&fake).await;
                let state = Rc::new(RefCell::new(ReadyCommand {
                    fail_stop: true,
                    ..Default::default()
                }));
                let task = opened.task.clone();
                let writer = state.clone();
                let (settled, observed_settle) = tokio::sync::oneshot::channel();
                fake.set_next_transport(ready_transport(
                    state.clone(),
                    None,
                    Box::pin(async move {
                        // Status is polled only after the protected Exited frame and EOF.
                        // Force Stop to fail in this precise post-terminal window.
                        let mut session = task.active_session().unwrap();
                        tokio::task::spawn_local(async move {
                            let result = session.settle(Duration::from_secs(1)).await;
                            let _ = settled.send(result);
                        });
                        while writer.borrow().stops == 0 {
                            tokio::task::yield_now().await;
                        }
                        Ok(HelperExit { is_success })
                    }),
                ));
                let command = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["true".into()])
                    .unwrap();
                let _ = opened.task.start(command, &deadline(&clock)).await;
                // Let the deliberately failed writer and independent status both run.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                let mut session = opened.task.active_session().unwrap();
                let result = session.observe(Duration::ZERO).await;
                let in_flight = observed_settle.await.unwrap();
                if is_success {
                    assert_eq!(
                        in_flight.unwrap().state(),
                        CommandState::Exited { exit_code: 0 }
                    );
                    assert_eq!(result.unwrap().state, CommandState::Exited { exit_code: 0 });
                    assert_eq!(
                        session
                            .settle(Duration::from_secs(1))
                            .await
                            .unwrap()
                            .state(),
                        CommandState::Exited { exit_code: 0 }
                    );
                    assert!(!opened.task.has_live_command());
                } else {
                    assert!(matches!(in_flight, Err(TaskRuntimeError::Transport)));
                    assert_eq!(result.unwrap_err(), TaskRuntimeError::Transport);
                    assert!(opened.task.has_live_command());
                }
                assert_eq!(state.borrow().stops, 1);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

fn export_request() -> ExportRequest {
    ExportRequest {
        exclude: Vec::new(),
        root: "/work".into(),
        paths: vec!["result".into()],
        max_bytes: 100,
    }
}
fn transfer_transport(frames: &[(FrameKind, Vec<u8>)]) -> HelperTransport {
    let mut bytes = Vec::new();
    for (kind, payload) in frames {
        task_protocol::write_frame(&mut bytes, *kind, payload).unwrap();
    }
    HelperTransport {
        input: Box::new(tokio::io::sink()),
        output: Box::new(io::Cursor::new(bytes)),
        stderr: Box::new(tokio::io::empty()),
        completion: Box::pin(async { Ok(HelperExit { is_success: true }) }),
        custody: Box::new(()),
    }
}
#[derive(Default)]
struct InstallFlushState {
    is_written: bool,
    has_prefix: bool,
    is_flushed: bool,
    is_input_dropped: bool,
    writer: Option<Waker>,
    reader: Option<Waker>,
}
struct InstallFlushInput(Rc<RefCell<InstallFlushState>>);
impl AsyncWrite for InstallFlushInput {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let (kind, _) =
            task_protocol::decode_header(bytes[..task_protocol::HEADER_BYTES].try_into().unwrap())
                .unwrap();
        if kind == FrameKind::TransferComplete {
            let mut state = self.0.borrow_mut();
            state.is_written = true;
            if let Some(reader) = state.reader.take() {
                reader.wake();
            }
        }
        Poll::Ready(Ok(bytes.len()))
    }
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let mut state = self.0.borrow_mut();
        if state.is_written && !state.has_prefix {
            state.writer = Some(cx.waker().clone());
            return Poll::Pending;
        }
        if state.is_written {
            state.is_flushed = true;
            if let Some(reader) = state.reader.take() {
                reader.wake();
            }
        }
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}
impl Drop for InstallFlushInput {
    fn drop(&mut self) {
        self.0.borrow_mut().is_input_dropped = true;
    }
}
struct InstallFlushOutput {
    state: Rc<RefCell<InstallFlushState>>,
    bytes: io::Cursor<Vec<u8>>,
}
impl AsyncRead for InstallFlushOutput {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        {
            let mut state = self.state.borrow_mut();
            if !state.is_written || (state.has_prefix && !state.is_flushed) {
                state.reader = Some(cx.waker().clone());
                return Poll::Pending;
            }
        }
        let result = Pin::new(&mut self.bytes).poll_read(cx, buffer);
        if self.bytes.position() > 0 {
            let mut state = self.state.borrow_mut();
            state.has_prefix = true;
            if let Some(writer) = state.writer.take() {
                writer.wake();
            }
        }
        result
    }
}

#[tokio::test(flavor = "current_thread")]
async fn install_writer_success_preserves_partial_terminal_header() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let state = Rc::new(RefCell::new(InstallFlushState::default()));
            let proof_state = state.clone();
            let mut bytes = Vec::new();
            task_protocol::write_frame(&mut bytes, FrameKind::TransferComplete, &[]).unwrap();
            fake.set_next_transport(HelperTransport {
                input: Box::new(InstallFlushInput(state.clone())),
                output: Box::new(InstallFlushOutput {
                    state: state.clone(),
                    bytes: io::Cursor::new(bytes),
                }),
                stderr: Box::new(tokio::io::empty()),
                completion: Box::pin(async move {
                    let state = proof_state.borrow();
                    assert!(state.has_prefix && state.is_flushed);
                    assert!(
                        !state.is_input_dropped,
                        "retain stdin until transport proof"
                    );
                    Ok(HelperExit { is_success: true })
                }),
                custody: Box::new(()),
            });
            let receipt = opened
                .task
                .install(
                    InstallRequest {
                        replace_directories: Vec::new(),
                        root: "/work".into(),
                        uid: 0,
                        gid: 0,
                        members: vec![],
                    },
                    Box::new(tokio::io::empty()),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(receipt.bytes(), 0);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

struct BrokenSink;
/// A helper input modeling a dead container: counts attempted write bytes,
/// drops the paired output's write half (releasing the stream's EOF only
/// AFTER a write was actually attempted, so a driver with a pending read must
/// yield to the writer first), and then fails.
struct CountingBrokenSink {
    writes: Rc<RefCell<usize>>,
    peer: Rc<RefCell<Option<tokio::io::DuplexStream>>>,
    tripped: Rc<tokio::sync::Notify>,
}
impl AsyncWrite for CountingBrokenSink {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        *self.writes.borrow_mut() += buf.len();
        self.peer.borrow_mut().take();
        self.tripped.notify_one();
        Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}
impl AsyncWrite for BrokenSink {
    fn poll_write(self: Pin<&mut Self>, _: &mut Context<'_>, _: &[u8]) -> Poll<io::Result<usize>> {
        Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()))
    }
    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()))
    }
    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn effect_free_transfer_admission_failures_do_not_acquire_fence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let invalid = InstallRequest {
                replace_directories: Vec::new(),
                root: "relative".into(),
                uid: 0,
                gid: 0,
                members: vec![],
            };
            assert!(matches!(
                opened
                    .task
                    .install(invalid, Box::new(tokio::io::empty()), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Admission)
            ));
            let mut invalid = export_request();
            invalid.paths = vec!["../escape".into()];
            assert!(matches!(
                opened
                    .task
                    .export(invalid, Box::new(tokio::io::sink()), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Admission)
            ));
            assert!(matches!(
                opened.task.resolve_user("", &deadline(&clock)).await,
                Err(TaskRuntimeError::Admission)
            ));
            assert!(!opened.task.has_live_command());
            opened
                .task
                .resolve_user("root", &deadline(&clock))
                .await
                .unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn expired_transfers_have_no_provider_effects_or_fence() {
    async fn refused<T>(
        operation: super::LocalBoxFuture<'_, Result<T, TaskRuntimeError>>,
        task: &super::TaskRuntime,
    ) {
        assert!(
            !task.has_live_command(),
            "expiry refuses before acquiring custody"
        );
        assert!(matches!(operation.await, Err(TaskRuntimeError::Deadline)));
        assert!(!task.has_live_command());
    }

    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let (opened, reaper, clock) = open_spec_clock(&fake, &spec(), sim.clone()).await;
            let before = (
                fake.creates(),
                fake.inspections(),
                fake.attachments(),
                fake.deletes(),
            );
            let expired = Deadline::from_timeout(clock.clone(), Duration::from_nanos(1));
            sim.advance_to(clock.now_ns() + 1);
            refused(
                opened.task.install(
                    InstallRequest {
                        replace_directories: Vec::new(),
                        root: "/work".into(),
                        uid: 0,
                        gid: 0,
                        members: vec![],
                    },
                    Box::new(tokio::io::empty()),
                    &expired,
                ),
                opened.task.as_ref(),
            )
            .await;
            for optional in [false, true] {
                let output = Box::new(tokio::io::sink());
                let operation = if optional {
                    opened
                        .task
                        .export_optional(export_request(), output, &expired)
                } else {
                    opened.task.export(export_request(), output, &expired)
                };
                refused(operation, opened.task.as_ref()).await;
            }
            refused(
                opened.task.resolve_user("root", &expired),
                opened.task.as_ref(),
            )
            .await;
            tokio::task::yield_now().await;
            assert_eq!(
                (
                    fake.creates(),
                    fake.inspections(),
                    fake.attachments(),
                    fake.deletes()
                ),
                before,
                "expired operations must not even inspect or attach to the provider"
            );
            assert!(fake.commands().is_empty());
            assert!(fake.installs().is_empty());
            assert_eq!(fake.stops(), 0);
            opened
                .task
                .resolve_user("root", &deadline(&clock))
                .await
                .unwrap();
            assert!(
                fake.attachments() > before.2,
                "valid admission remains usable"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn raw_helper_export_over_4096_members_reaches_the_runtime_receipt() {
    use std::io::Read;
    tokio::task::LocalSet::new()
        .run_until(async {
            let source = tempfile::tempdir().unwrap();
            let count = task_protocol::MAX_ITEMS + 17;
            for index in 0..count {
                std::fs::write(source.path().join(format!("entry-{index:05}")), b"x").unwrap();
            }
            let request = ExportRequest {
                root: source.path().to_str().unwrap().into(),
                paths: vec![],
                max_bytes: count as u64,
                exclude: Vec::new(),
            };
            let mut wire = tempfile::NamedTempFile::new().unwrap();
            raw_helper_operations::export(request.clone(), wire.as_file_mut()).unwrap();
            let fake = FakeMechanism::new();
            // This row proves capacity, not latency: an export of
            // `MAX_ITEMS + 17` members must reach the runtime receipt intact.
            // The runtime-side export is ~0.35s of real work on an idle host,
            // so a wall-clock deadline here has only a few times' headroom and
            // a contended runner turns the incidental bound into a `Deadline`
            // failure. Bound it on the injected virtual clock instead, which
            // this test never advances: the deadline stays a ceiling that
            // cannot fire, and nothing about the claim is weakened.
            let (opened, reaper, clock) =
                open_spec_clock(&fake, &spec(), Rc::new(SimClock::new())).await;
            fake.set_next_transport(HelperTransport {
                input: Box::new(tokio::io::sink()),
                output: Box::new(tokio::fs::File::from_std(wire.reopen().unwrap())),
                stderr: Box::new(tokio::io::empty()),
                completion: Box::pin(async { Ok(HelperExit { is_success: true }) }),
                custody: Box::new(()),
            });
            let (receipt, spool) = opened
                .task
                .export_optional_spooled(request, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(receipt.members().len(), count);
            assert_eq!(receipt.bytes(), count as u64);
            assert!(receipt.missing_paths().is_empty());
            for (index, member) in receipt.members().iter().enumerate() {
                assert_eq!(member.path, format!("entry-{index:05}"));
                assert_eq!(member.kind, MemberKind::File);
                let expected: [u8; 32] = Sha256::digest(b"x").into();
                assert_eq!(member.sha256, expected);
            }
            let mut data = spool.reopen().unwrap();
            let mut block = [0u8; 1024];
            let mut bytes = 0;
            loop {
                let count = data.read(&mut block).unwrap();
                if count == 0 {
                    break;
                }
                assert!(block[..count].iter().all(|byte| *byte == b'x'));
                bytes += count;
            }
            assert_eq!(bytes, count);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn export_accepts_split_large_manifest_but_rejects_cross_frame_conflicts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for fault in [
                None,
                Some("duplicate"),
                Some("file_parent"),
                Some("link_parent"),
                Some("reverse_parent"),
            ] {
                let fake = FakeMechanism::new();
                let (opened, reaper, clock) = open(&fake).await;
                let mut members: Vec<_> = (0..task_protocol::MAX_ITEMS + 17)
                    .map(|index| TransferMember {
                        path: format!("entry-{index:04}"),
                        kind: MemberKind::File,
                        mode: 0o600,
                        length: 1,
                        sha256: Sha256::digest(b"x").into(),
                    })
                    .collect();
                match fault {
                    Some("duplicate") => members.last_mut().unwrap().path = "entry-0000".into(),
                    Some("file_parent") => {
                        members.last_mut().unwrap().path = "entry-0000/child".into();
                    }
                    Some("link_parent") => {
                        members[0].kind = MemberKind::Symlink;
                        members.last_mut().unwrap().path = "entry-0000/child".into();
                    }
                    Some("reverse_parent") => {
                        members[0].path = "later/child".into();
                        members.last_mut().unwrap().path = "later".into();
                    }
                    _ => {}
                }
                let mut wire = tempfile::NamedTempFile::new().unwrap();
                let mut manifest_bytes = 0;
                for chunk in members.chunks(256) {
                    let payload = task_protocol::encode_members(chunk).unwrap();
                    assert!(payload.len() <= task_protocol::MAX_FRAME_BYTES);
                    manifest_bytes += payload.len();
                    task_protocol::write_frame(
                        wire.as_file_mut(),
                        FrameKind::TransferManifest,
                        &payload,
                    )
                    .unwrap();
                }
                assert!(
                    manifest_bytes > task_protocol::MAX_FRAME_BYTES,
                    "regression requires a valid inventory larger than one frame"
                );
                let block = [b'x'; task_protocol::MAX_FRAME_BYTES];
                let mut remaining = members.len();
                while remaining > 0 {
                    let count = remaining.min(block.len());
                    task_protocol::write_frame(
                        wire.as_file_mut(),
                        FrameKind::TransferData,
                        &block[..count],
                    )
                    .unwrap();
                    remaining -= count;
                }
                task_protocol::write_frame(wire.as_file_mut(), FrameKind::TransferComplete, &[])
                    .unwrap();
                fake.set_next_transport(HelperTransport {
                    input: Box::new(tokio::io::sink()),
                    output: Box::new(tokio::fs::File::from_std(wire.reopen().unwrap())),
                    stderr: Box::new(tokio::io::empty()),
                    completion: Box::pin(async { Ok(HelperExit { is_success: true }) }),
                    custody: Box::new(()),
                });
                let result = opened
                    .task
                    .export(
                        ExportRequest {
                            exclude: Vec::new(),
                            root: "/work".into(),
                            paths: vec![],
                            max_bytes: members.len() as u64,
                        },
                        Box::new(tokio::io::sink()),
                        &deadline(&clock),
                    )
                    .await;
                // SessionValidator validates the combined inventory: neither a
                // file nor a link can be a parent, even across manifest frames.
                if fault.is_some() {
                    assert!(
                        matches!(result, Err(TaskRuntimeError::Protocol)),
                        "{fault:?}"
                    );
                    assert!(
                        opened.task.has_live_command(),
                        "{fault:?} remains uncertain"
                    );
                } else {
                    let receipt = result.unwrap();
                    assert_eq!(receipt.members(), members.as_slice());
                    assert_eq!(receipt.bytes(), members.len() as u64);
                    assert!(!opened.task.has_live_command());
                }
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn completed_export_policy_and_local_sink_errors_release_fence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            fake.set_next_transport(transfer_transport(&[
                (
                    FrameKind::TransferManifest,
                    task_protocol::encode_members(&[]).unwrap(),
                ),
                (FrameKind::TransferComplete, vec![]),
            ]));
            assert!(matches!(
                opened
                    .task
                    .export(
                        export_request(),
                        Box::new(tokio::io::sink()),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Protocol)
            ));
            assert!(
                !opened.task.has_live_command(),
                "validated completion survives missing required selection"
            );
            let bytes = b"result".to_vec();
            let members = task_protocol::encode_members(&[TransferMember {
                path: "result".into(),
                kind: MemberKind::File,
                mode: 0o600,
                length: bytes.len() as u64,
                sha256: Sha256::digest(&bytes).into(),
            }])
            .unwrap();
            fake.set_next_transport(transfer_transport(&[
                (FrameKind::TransferManifest, members),
                (FrameKind::TransferData, bytes),
                (FrameKind::TransferComplete, vec![]),
            ]));
            assert!(matches!(
                opened
                    .task
                    .export(export_request(), Box::new(BrokenSink), &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Transport)
            ));
            assert!(
                !opened.task.has_live_command(),
                "local sink failure is not remote uncertainty"
            );
            opened.task.activate_agent(None).unwrap();
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn refused_export_releases_only_after_failure_status_and_allows_freeze() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (is_success, trailing, expected) in [
                (false, false, TaskRuntimeError::Refused),
                (true, false, TaskRuntimeError::Uncertain),
                (false, true, TaskRuntimeError::Protocol),
            ] {
                let fake = FakeMechanism::new();
                let (opened, reaper, clock) = open(&fake).await;
                let mut frames = vec![(FrameKind::Failed, vec![])];
                if trailing {
                    frames.push((FrameKind::TransferComplete, vec![]));
                }
                let mut transport = transfer_transport(&frames);
                transport.completion = Box::pin(async move { Ok(HelperExit { is_success }) });
                fake.set_next_transport(transport);
                let result = opened
                    .task
                    .export(
                        export_request(),
                        Box::new(tokio::io::sink()),
                        &deadline(&clock),
                    )
                    .await;
                assert!(matches!(result, Err(error) if error == expected));
                if expected == TaskRuntimeError::Refused {
                    assert!(!opened.task.has_live_command());
                    fake.set_next_transport(transfer_transport(&[
                        (
                            FrameKind::TransferManifest,
                            task_protocol::encode_members(&[]).unwrap(),
                        ),
                        (FrameKind::TransferComplete, vec![]),
                    ]));
                    opened
                        .task
                        .export_optional(
                            export_request(),
                            Box::new(tokio::io::sink()),
                            &deadline(&clock),
                        )
                        .await
                        .unwrap();
                    opened.task.activate_agent(None).unwrap();
                    opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
                } else {
                    assert!(opened.task.has_live_command());
                }
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn export_digest_mismatch_does_not_claim_definite_remote_completion() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let members = task_protocol::encode_members(&[TransferMember {
                path: "result".into(),
                kind: MemberKind::File,
                mode: 0o600,
                length: 1,
                sha256: Sha256::digest(b"a").into(),
            }])
            .unwrap();
            fake.set_next_transport(transfer_transport(&[
                (FrameKind::TransferManifest, members),
                (FrameKind::TransferData, b"b".to_vec()),
                (FrameKind::TransferComplete, vec![]),
            ]));
            assert!(matches!(
                opened
                    .task
                    .export(
                        export_request(),
                        Box::new(tokio::io::sink()),
                        &deadline(&clock)
                    )
                    .await,
                Err(TaskRuntimeError::Protocol)
            ));
            assert!(
                opened.task.has_live_command(),
                "digest failure precedes terminal/status/identity proof"
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn incomplete_protocol_and_generation_loss_keep_transfer_fence() {
    tokio::task::LocalSet::new()
        .run_until(async {
        for replace_generation in [false, true] {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let mut transport = if replace_generation {
                transfer_transport(&[
                (FrameKind::TransferManifest, task_protocol::encode_members(&[]).unwrap()),
                (FrameKind::TransferComplete, vec![]),
            ])
            } else {
                transfer_transport(&[(FrameKind::TransferData, b"undeclared".to_vec())])
            };
            if replace_generation {
                let fake = fake.clone();
                transport.completion = Box::pin(async move {
                    fake.replace_generation();
                    Ok(HelperExit { is_success: true })
                });
            }
            fake.set_next_transport(transport);
            let result = opened.task.export_optional(export_request(), Box::new(tokio::io::sink()), &deadline(&clock)).await;
            assert!(matches!(result, Err(error) if error == if replace_generation { TaskRuntimeError::Identity } else { TaskRuntimeError::Protocol }));
            assert!(opened.task.has_live_command());
            let command = opened.task.command(CommandPurpose::Harness, vec!["true".into()]).unwrap();
            assert!(matches!(opened.task.start(command, &deadline(&clock)).await, Err(TaskRuntimeError::Busy)));
            opened.task.activate_agent(None).unwrap_err();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        }
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn resolved_home_uses_raw_phase_inputs_without_shell_or_secret_defaults() {
    use super::{TaskContextRequest, TaskHomePolicy, TaskUserResolution};
    tokio::task::LocalSet::new()
        .run_until(async {
            for (policy, explicit_home) in [
                (TaskHomePolicy::ResolvedUserDefault, None),
                (TaskHomePolicy::ResolvedUserDefault, Some("/image-home")),
                (TaskHomePolicy::ResolvedUserDefault, Some("/authored-home")),
                (TaskHomePolicy::ResolvedUserDefault, Some("")),
                (TaskHomePolicy::Preserve, None),
            ] {
                for role in [TaskRole::Agent, TaskRole::Verifier] {
                    let fake = FakeMechanism::new();
                    let mut environment = BTreeMap::from([("PUBLIC".into(), "literal".into())]);
                    if let Some(home) = explicit_home {
                        environment.insert("HOME".into(), home.into());
                    }
                    fake.set_command_context_base(TaskContextRequest {
                        user: TaskUserResolution::Lookup(
                            if role == TaskRole::Agent { "1000" } else { "0" }.into(),
                        ),
                        cwd: "/work".into(),
                        environment,
                        home_policy: policy,
                    });
                    let mut spec = spec();
                    spec.user = None;
                    spec.secret_environment
                        .insert("API_KEY".into(), SecretValue::new("private"));
                    let (opened, reaper, clock) = open_spec_role(
                        &fake,
                        &spec,
                        Rc::new(aiperf_core::clock::SimClock::new()),
                        role,
                    )
                    .await;
                    let expected_home = explicit_home.or(match policy {
                        TaskHomePolicy::Preserve => None,
                        TaskHomePolicy::ResolvedUserDefault if role == TaskRole::Agent => {
                            Some("/home/proofuser")
                        }
                        TaskHomePolicy::ResolvedUserDefault => Some("/root"),
                    });
                    let context = opened.task.command_context().unwrap();
                    assert_eq!(
                        context.environment.get("HOME").map(String::as_str),
                        expected_home
                    );
                    assert_eq!(context.environment["PUBLIC"], "literal");
                    assert!(!context.environment.contains_key("SHELL"));
                    assert!(!context.environment.contains_key("API_KEY"));
                    let root = opened
                        .task
                        .resolve_user("0", &deadline(&clock))
                        .await
                        .unwrap();
                    let expected_root = explicit_home.or(match policy {
                        TaskHomePolicy::Preserve => None,
                        TaskHomePolicy::ResolvedUserDefault => Some("/root"),
                    });
                    assert_eq!(root.uid, 0);
                    assert_eq!(
                        root.environment.get("HOME").map(String::as_str),
                        expected_root
                    );
                    assert!(!root.environment.contains_key("SHELL"));
                    assert!(!root.environment.contains_key("API_KEY"));
                    assert_eq!(
                        opened
                            .task
                            .command_context()
                            .unwrap()
                            .environment
                            .get("HOME")
                            .map(String::as_str),
                        expected_home
                    );
                    if role == TaskRole::Agent {
                        opened.task.activate_agent(None).unwrap();
                    }
                    let command = opened
                        .task
                        .command(
                            if role == TaskRole::Agent {
                                CommandPurpose::Agent
                            } else {
                                CommandPurpose::Verifier
                            },
                            vec!["true".into()],
                        )
                        .unwrap();
                    assert_eq!(
                        command.environment.get("HOME").map(String::as_str),
                        expected_home
                    );
                    assert!(!command.environment.contains_key("SHELL"));
                    assert!(!command.environment.contains_key("API_KEY"));
                    fake.push_command(FakeCommand {
                        stdout: b"output private".to_vec(),
                        ..Default::default()
                    });
                    let mut session = opened.task.start(command, &deadline(&clock)).await.unwrap();
                    let observed = session.observe(Duration::from_secs(1)).await.unwrap();
                    assert_eq!(observed.state, CommandState::Exited { exit_code: 0 });
                    assert_eq!(observed.stdout, b"output [REDACTED]");
                    assert_eq!(observed.raw_output_bytes, b"output private".len() as u64);
                    let commands = fake.commands();
                    assert_eq!(commands.len(), 1);
                    assert_eq!(
                        commands[0].environment.get("API_KEY").map(String::as_str),
                        if role == TaskRole::Agent {
                            Some("private")
                        } else {
                            None
                        }
                    );
                    assert_eq!(
                        commands[0].environment.get("HOME").map(String::as_str),
                        expected_home
                    );
                    assert!(!commands[0].environment.contains_key("SHELL"));
                    assert!(
                        !opened
                            .task
                            .command_context()
                            .unwrap()
                            .environment
                            .contains_key("API_KEY")
                    );
                    opened.guard.close().await.unwrap();
                    reaper.drain().await;
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn backend_default_identity_is_observed_without_request_and_lookup_stays_explicit() {
    use super::{TaskContextRequest, TaskHomePolicy, TaskUserResolution};
    use crate::model::wire::task::protocol::ResolvedUser;
    use crate::model::wire::task::runtime::HelperMode;

    tokio::task::LocalSet::new()
        .run_until(async {
            for policy in [
                TaskHomePolicy::Preserve,
                TaskHomePolicy::ResolvedUserDefault,
            ] {
                let fake = FakeMechanism::new();
                fake.set_command_context_base(TaskContextRequest {
                    user: TaskUserResolution::BackendDefault,
                    cwd: "/work".into(),
                    environment: BTreeMap::new(),
                    home_policy: policy,
                });
                let user = ResolvedUser {
                    uid: 0,
                    gid: 1234,
                    groups: vec![5678],
                    home: "/root".into(),
                    shell: "/bin/sh".into(),
                };
                let mut transport =
                    transfer_transport(&[(FrameKind::Resolved, user.encode().unwrap())]);
                // Any fabricated Resolve request or stdin flush fails this fixture.
                transport.input = Box::new(BrokenSink);
                fake.set_next_transport(transport);
                let mut selected = spec();
                selected.user = None;
                let (opened, reaper, clock) = open_spec(&fake, &selected).await;
                let actual = opened.task.command_context().unwrap();
                assert_eq!(
                    (actual.uid, actual.gid, actual.groups.as_slice()),
                    (0, 1234, &[5678][..])
                );
                assert_eq!(
                    actual.environment.get("HOME").map(String::as_str),
                    if policy == TaskHomePolicy::Preserve {
                        None
                    } else {
                        Some("/root")
                    }
                );
                assert!(!actual.environment.contains_key("SHELL"));
                let harness = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["true".into()])
                    .unwrap();
                assert_eq!(
                    (harness.uid, harness.gid, harness.groups.as_slice()),
                    (0, 1234, &[5678][..])
                );
                let explicit_root = opened
                    .task
                    .resolve_user("0", &deadline(&clock))
                    .await
                    .unwrap();
                assert_eq!((explicit_root.uid, explicit_root.gid), (0, 0));
                assert!(explicit_root.groups.is_empty());
                assert_eq!(opened.task.command_context().unwrap().gid, 1234);
                assert_eq!(
                    fake.helper_modes(),
                    vec![HelperMode::CurrentIdentityV2, HelperMode::CommandV2]
                );
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn backend_default_identity_requires_exact_terminal_status_and_generation_without_fallback() {
    use super::{TaskContextRequest, TaskHomePolicy, TaskUserResolution};
    use crate::model::wire::task::protocol::ResolvedUser;
    use crate::model::wire::task::runtime::HelperMode;

    tokio::task::LocalSet::new()
        .run_until(async {
            for fault in ["missing", "duplicate", "malformed", "status", "generation"] {
                let fake = FakeMechanism::new();
                let (opened, reaper, _) = open(&fake).await;
                let user = ResolvedUser {
                    uid: 0,
                    gid: 1234,
                    groups: vec![5678],
                    home: "/root".into(),
                    shell: "/bin/sh".into(),
                };
                let frame = (FrameKind::Resolved, user.encode().unwrap());
                let frames = match fault {
                    "missing" => vec![],
                    "duplicate" => vec![frame.clone(), frame],
                    "malformed" => vec![(FrameKind::Resolved, vec![0; 4])],
                    _ => vec![frame],
                };
                let mut transport = transfer_transport(&frames);
                transport.input = Box::new(BrokenSink);
                let provider = fake.clone();
                transport.completion = Box::pin(async move {
                    if fault == "generation" {
                        provider.replace_generation();
                    }
                    Ok(HelperExit {
                        is_success: fault != "status",
                    })
                });
                fake.set_next_transport(transport);
                let result = super::command::transfer::resolve_context(
                    opened.task.resource_state(),
                    TaskContextRequest {
                        user: TaskUserResolution::BackendDefault,
                        cwd: "/work".into(),
                        environment: BTreeMap::new(),
                        home_policy: TaskHomePolicy::Preserve,
                    },
                )
                .await;
                let expected = match fault {
                    "missing" => TaskRuntimeError::Uncertain,
                    "status" => TaskRuntimeError::Transport,
                    "generation" => TaskRuntimeError::Identity,
                    _ => TaskRuntimeError::Protocol,
                };
                assert!(matches!(result, Err(error) if error == expected), "{fault}");
                assert_eq!(
                    fake.helper_modes(),
                    vec![HelperMode::CurrentIdentityV2],
                    "no guessed lookup fallback: {fault}"
                );
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn named_user_resolution_is_only_before_agent_mutation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let user = opened
                .task
                .resolve_user("alice", &deadline(&clock))
                .await
                .unwrap();
            assert_eq!((user.uid, user.gid), (1000, 1000));
            assert!(!user.environment.contains_key("HOME"));
            assert!(!user.environment.contains_key("SHELL"));
            opened.task.activate_agent(None).unwrap();
            assert!(matches!(
                opened.task.resolve_user("root", &deadline(&clock)).await,
                Err(TaskRuntimeError::Phase)
            ));
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_capture_inventory_keeps_final_agent_values_without_later_scope_extension() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
                aiperf_core::model::exchange::redact::SecretValues::new([
                    "original-mcp-value".into()
                ]),
            );
            opened.task.bind_persistence_secrets(scope.clone()).unwrap();
            opened.task.activate_agent(None).unwrap();
            scope
                .extend(&aiperf_core::model::exchange::redact::SecretValues::new([
                    "actual-scoped-gateway-value".into(),
                ]))
                .unwrap();
            opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            let original = opened.task.capture_redactions().unwrap();
            assert!(original.contains_text("original-mcp-value"));
            assert!(original.contains_text("actual-scoped-gateway-value"));
            scope
                .extend(&aiperf_core::model::exchange::redact::SecretValues::new([
                    "later-verifier-value".into(),
                ]))
                .unwrap();
            assert!(!original.contains_text("later-verifier-value"));
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("later-direct-verifier-value")])
                .unwrap();
            assert!(
                !opened
                    .task
                    .capture_redactions()
                    .unwrap()
                    .contains_text("later-direct-verifier-value")
            );
            assert!(
                !opened
                    .task
                    .capture_redactions()
                    .unwrap()
                    .contains_text("later-verifier-value")
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn quiescence_validation_uses_original_pointer_phase_and_live_resource_generation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let foreign = FakeMechanism::new();
            let (other, other_reaper, _) = open(&foreign).await;
            let cleanup = deadline(&clock);
            let original = opened.task.quiesce_agent(&cleanup).await.unwrap();
            let other_q = other.task.quiesce_agent(&cleanup).await.unwrap();
            // Quiescence before activation is a real original boundary too.
            opened
                .task
                .validate_quiescence(&original, &cleanup)
                .await
                .unwrap();
            opened
                .task
                .validate_quiesced_resources(&original, &cleanup)
                .await
                .unwrap();
            assert_eq!(
                opened.task.validate_quiescence(&other_q, &cleanup).await,
                Err(TaskRuntimeError::Identity)
            );
            fake.replace_generation();
            assert_eq!(
                opened.task.validate_quiescence(&original, &cleanup).await,
                Err(TaskRuntimeError::Identity)
            );
            opened.guard.close().await.unwrap();
            other.guard.close().await.unwrap();
            reaper.drain().await;
            other_reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn quiescence_validation_refuses_actual_live_verifier_without_minting_a_new_boundary() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let cleanup = deadline(&clock);
            let original = opened.task.quiesce_agent(&cleanup).await.unwrap();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let command = opened
                .task
                .command(CommandPurpose::Verifier, vec!["verify".into()])
                .unwrap();
            let mut session = opened.task.start(command, &cleanup).await.unwrap();
            assert_eq!(
                opened.task.validate_quiescence(&original, &cleanup).await,
                Err(TaskRuntimeError::Busy)
            );
            session.settle(Duration::from_secs(1)).await.unwrap();
            opened
                .task
                .validate_quiesced_resources(&original, &cleanup)
                .await
                .unwrap();
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn private_root_retirement_requires_original_quiescence_and_live_stream() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let owner = opened.task.command_context().unwrap();
            let request = InstallRequest {
                root: "/tmp/new-private-root".into(),
                uid: owner.uid,
                gid: owner.gid,
                members: Vec::new(),
                replace_directories: Vec::new(),
            };
            let mut wrong_owner = request.clone();
            wrong_owner.uid += 1;
            assert_eq!(
                opened
                    .task
                    .prepare_private_root(
                        wrong_owner,
                        Box::new(tokio::io::empty()),
                        &deadline(&clock)
                    )
                    .await
                    .err(),
                Some(TaskRuntimeError::Admission)
            );
            assert!(!opened.task.has_live_command());
            let receipt = opened
                .task
                .prepare_private_root(
                    request.clone(),
                    Box::new(tokio::io::empty()),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            let root = receipt;
            assert_eq!(root.path(), request.root);
            assert_eq!(root.identity(), &opened.task.identity());
            assert!(!opened.task.has_live_command());
            assert_eq!(
                opened
                    .task
                    .retire_private_root(root, &deadline(&clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Phase)
            );
            // A rejected consuming retirement drops the handle, not original
            // registry custody or its barrier. Use a second original root below.
            let mut next = request.clone();
            next.root.push_str("-retained");
            let mut root = opened
                .task
                .prepare_private_root(next, Box::new(tokio::io::empty()), &deadline(&clock))
                .await
                .unwrap();
            let quiescence = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            opened
                .task
                .validate_quiescence(&quiescence, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(
                opened
                    .task
                    .validate_quiesced_resources(&quiescence, &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Uncertain)
            );
            let archive = opened
                .task
                .archive_private_root(&mut root, vec!["sessions".into()], &deadline(&clock))
                .await;
            #[cfg(unix)]
            {
                let archive = archive.unwrap();
                assert!(archive.members.is_empty());
                assert_eq!(archive.missing_paths, ["sessions"]);
            }
            #[cfg(not(unix))]
            assert!(matches!(
                archive,
                Err(super::TaskCaptureError::Runtime(
                    TaskRuntimeError::Unsupported
                ))
            ));
            let receipt = opened
                .task
                .retire_private_root(root, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(receipt.bytes(), 0);
            // The first abandoned original root still fences the resource.
            assert_eq!(
                opened
                    .task
                    .validate_quiesced_resources(&quiescence, &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Uncertain)
            );
            // Ordinary reuse is distinct and does not manufacture freshness evidence.
            let reused = opened
                .task
                .install(request, Box::new(tokio::io::empty()), &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(reused.private_root(), None);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn original_private_archive_and_retirement_clear_barrier_after_agent_allowance_expired() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let (opened, reaper, _) = open_spec_clock(&fake, &spec(), clock.clone()).await;
            opened
                .task
                .activate_agent(Some(aiperf_core::clock::ClockDeadline::from_started(
                    clock.clone(),
                    0,
                    1,
                )))
                .unwrap();
            let owner = opened.task.command_context().unwrap();
            let mut root = opened
                .task
                .prepare_private_root(
                    InstallRequest {
                        root: "/tmp/native-root".into(),
                        uid: owner.uid,
                        gid: owner.gid,
                        members: vec![],
                        replace_directories: vec![],
                    },
                    Box::new(tokio::io::empty()),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            fake.set_export_file(
                "/tmp/native-root/sessions/native.jsonl".into(),
                b"native-history".to_vec(),
            );
            let q = opened.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            sim.advance_to(1);
            opened
                .task
                .validate_quiescence(&q, &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(
                opened
                    .task
                    .validate_quiesced_resources(&q, &deadline(&clock))
                    .await,
                Err(TaskRuntimeError::Uncertain)
            );
            let verifier = opened
                .task
                .command(CommandPurpose::Verifier, vec!["verify".into()])
                .unwrap();
            assert_eq!(
                opened.task.start(verifier, &deadline(&clock)).await.err(),
                Some(TaskRuntimeError::Uncertain)
            );
            assert!(fake.commands().is_empty());
            let foreign = FakeMechanism::new();
            let (other, other_reaper, _) = open_spec_clock(&foreign, &spec(), clock.clone()).await;
            other.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            assert_eq!(
                other
                    .task
                    .archive_private_root(
                        &mut root,
                        vec!["sessions/native.jsonl".into()],
                        &deadline(&clock)
                    )
                    .await
                    .err(),
                Some(super::TaskCaptureError::Runtime(TaskRuntimeError::Identity))
            );
            let archive = opened
                .task
                .archive_private_root(
                    &mut root,
                    vec!["sessions/native.jsonl".into(), "missing".into()],
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(archive.members.len(), 1);
            assert_eq!(archive.members[0].member.path, "sessions/native.jsonl");
            assert_eq!(
                (
                    archive.members[0].modified_seconds,
                    archive.members[0].modified_nanoseconds
                ),
                (123, 456)
            );
            let mut reader = archive.payload.try_clone().unwrap();
            std::io::Seek::rewind(&mut reader).unwrap();
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut reader, &mut bytes).unwrap();
            assert_eq!(bytes, b"native-history");
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(archive.payload.metadata().unwrap().nlink(), 0);
            }
            assert_eq!(archive.missing_paths, ["missing"]);
            assert!(archive.omitted_paths.is_empty());
            opened
                .task
                .retire_private_root(root, &deadline(&clock))
                .await
                .unwrap();
            opened
                .task
                .validate_quiesced_resources(&q, &deadline(&clock))
                .await
                .unwrap();
            assert!(
                opened
                    .task
                    .command(CommandPurpose::Verifier, vec!["verify".into()])
                    .is_ok()
            );
            assert!(
                fake.commands().is_empty(),
                "archive/cleanup never run a new Agent or Harness command"
            );
            other.guard.close().await.unwrap();
            other_reaper.drain().await;
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

/// A source that implements only the construction requirement, so every
/// injection hook is answered by its trait default.
#[derive(Debug)]
struct DefaultSource;

impl super::TaskMechanismSource for DefaultSource {
    fn build(
        &self,
        _worker_id: &str,
        _clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn super::TaskMechanism>, TaskRuntimeError> {
        panic!("hook defaults are answered without building a worker");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn every_source_hook_defaults_to_the_unchanged_composition() {
    let source = DefaultSource;
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    assert!(!source.binds_trial_custody_directory());
    assert!(!source.reconstructs_journal_custody());
    assert!(source.image_runtime(&clock, None, None).is_none());
    assert!(
        source
            .open_orphan_sweeper(&clock, OrphanSweepBounds::WORKER)
            .is_none()
    );
    assert!(
        source
            .open_orphan_sweeper(&clock, OrphanSweepBounds::COORDINATOR)
            .is_none()
    );
    #[cfg(unix)]
    {
        let directory = tempfile::tempfile().unwrap();
        let execution = crate::model::wire::task::runtime::TrialExecutionContext {
            profile: "profile".into(),
            task: "task".into(),
            repetition_index: 0,
            trial: 0,
            generation: 0,
        };
        assert_eq!(
            source
                .reconcile_verifier_custody(&directory, &execution, &clock, &deadline(&clock))
                .await,
            Err(TaskRuntimeError::Unsupported)
        );
    }
    assert!(!FakeMechanism::new().admits_keyed_capture());
}

/// The two sweep policies are distinct values, not one collapsed bound: a
/// coordinator resuming a run keeps the wider listing pass, while an
/// independent worker stays at one minute per pass.
#[test]
fn orphan_sweep_bounds_keep_coordinator_and_worker_policies_distinct() {
    use std::time::Duration;
    assert_eq!(OrphanSweepBounds::WORKER.listing, Duration::from_secs(60));
    assert_eq!(OrphanSweepBounds::WORKER.removal, Duration::from_secs(60));
    assert_eq!(
        OrphanSweepBounds::COORDINATOR.listing,
        Duration::from_secs(120)
    );
    assert_eq!(
        OrphanSweepBounds::COORDINATOR.removal,
        Duration::from_secs(60)
    );
    assert_ne!(OrphanSweepBounds::WORKER, OrphanSweepBounds::COORDINATOR);
}

/// A topology the selected mechanism cannot start is refused with the
/// topology-specific variant, not the generic backend-capability one. The
/// retained run summary carries this variant's `Display`, so the refusal names
/// the authored configuration instead of blaming the harness for a documented
/// unsupported topology.
#[test]
fn a_topology_without_a_startup_plan_is_refused_as_unsupported_topology() {
    use crate::model::wire::plan::{ComposeProjectPlan, ComposeServiceName};
    use crate::model::wire::task::topology::{
        ComposeMainSource, ComposeNetworkPolicy, HarborComposeTopology,
    };
    use aiperf_core::digest::artifact_digest::ArtifactDigest;

    use super::TaskTopologyRequest;

    let archive: std::sync::Arc<[u8]> = std::sync::Arc::from(&b"environment-tree"[..]);
    let topology = HarborComposeTopology {
        project: ComposeProjectPlan {
            definition_path: "environment/docker-compose.yaml".into(),
            services: BTreeSet::from([
                ComposeServiceName::parse("main").unwrap(),
                ComposeServiceName::parse("sidecar").unwrap(),
            ]),
            build_timeout: Duration::from_secs(600),
            startup_timeout: Some(Duration::from_secs(120)),
        },
        compose_file: Some(b"services:\n  main:\n    build: .\n".to_vec()),
        extra_overlays: Vec::new(),
        main_source: ComposeMainSource::Build,
        storage_mb: Some(512),
        // `TaskTopologyRequest::validate` proves the retained archive bytes
        // match this digest, so it is computed from the archive rather than
        // fabricated.
        environment_archive_digest: ArtifactDigest::from_bytes(&archive),
        writable_mount_targets: vec!["/logs".into()],
        network: ComposeNetworkPolicy::Public,
    };
    let request = TaskTopologyRequest {
        topology,
        environment_archive: archive,
    };
    // The scripted fake declares no startup plan, which is exactly the Docker
    // mechanism's shape for an authored multi-service topology.
    let factory = EvalTaskFactory::new(Rc::new(FakeMechanism::new()));
    let label = EnvLabel::new("task-runtime-test").unwrap();
    let spec = spec();
    // `PreparedTaskOpen` carries no `Debug`, so the refusal is matched rather
    // than unwrapped with `expect_err`.
    let error = match factory.admit(TaskAdmissionRequest {
        source_install: None,
        topology: Some(&request),
        spec: &spec,
        label: &label,
        task_id: "compose-task",
        execution: None,
        role: TaskRole::Agent,
    }) {
        Ok(_) => panic!("a topology without a startup plan must be refused"),
        Err(error) => error,
    };
    assert_eq!(error, TaskRuntimeError::UnsupportedTopology);
}
