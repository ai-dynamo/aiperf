// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original runtime producer/consumer controls over effect-only framed transport.

use super::*;
use crate::execution::task_runtime::{
    EvalTaskFactory, OpenTaskBudget, OpenedTask, TaskAdmissionRequest,
    test_support::{FakeCommand, FakeMechanism},
};
use crate::model::wire::task::runtime::TaskRole;
use aiperf_core::clock::SimClock;
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
};
use std::collections::BTreeMap;

fn template() -> InvocationTemplate {
    InvocationTemplate {
        bootstrap: "trusted-bootstrap".into(),
        argv: vec!["sh".into(), "-c".into(), "actual-cli".into()],
        assignments: "".into(),
        output_name: "native-cli.txt",
        output_kind: PublicOutputKind::Generic,
        archive_selections: vec![ProviderArchiveSelection {
            source: "sessions",
            destination: "sessions",
        }],
    }
}

#[cfg(unix)]
struct ProjectionDelay {
    clock: Rc<SimClock>,
    at: usize,
}
#[cfg(unix)]
impl ProjectionDelay {
    fn advance_at(&self, at: usize) {
        if self.at == at {
            self.clock.advance_to(601_000_000_000);
        }
    }
}

#[cfg(unix)]
struct Sink {
    runtime: Rc<TaskRuntime>,
    clock: Rc<dyn Clock>,
    delay: Option<ProjectionDelay>,
    preserved: Vec<std::fs::File>,
    finished: usize,
    output: Vec<std::fs::File>,
    expected_kind: PublicOutputKind,
    fail_output: bool,
    unavailable_output: bool,
    fail_preserve: bool,
    fail_finish: bool,
    public_loss: bool,
}
#[cfg(unix)]
impl Sink {
    fn new(runtime: Rc<TaskRuntime>, clock: &Rc<dyn Clock>) -> Self {
        Self {
            runtime,
            clock: clock.clone(),
            delay: None,
            preserved: vec![],
            finished: 0,
            output: vec![],
            expected_kind: PublicOutputKind::Generic,
            fail_output: false,
            unavailable_output: false,
            fail_preserve: false,
            fail_finish: false,
            public_loss: false,
        }
    }
}
#[cfg(unix)]
impl ProviderArchiveSink for Sink {
    fn preserve<'a>(
        &'a mut self,
        _selection: &'a ProviderArchiveSelection,
        snapshot: &'a crate::execution::task_runtime::PrivateRootArchive,
    ) -> crate::execution::task_runtime::LocalBoxFuture<'a, Result<(), ProviderArchiveError>> {
        Box::pin(async move {
            let verifier = self
                .runtime
                .command(CommandPurpose::Verifier, vec!["verify".into()])
                .unwrap();
            assert!(matches!(
                self.runtime
                    .start(
                        verifier,
                        &Deadline::from_timeout(self.clock.clone(), Duration::from_secs(30))
                    )
                    .await,
                Err(TaskRuntimeError::Uncertain)
            ));
            if let Some(delay) = &self.delay {
                delay.advance_at(self.preserved.len() + 1);
            }
            if self.fail_preserve {
                return Err(ProviderArchiveError::Persistence);
            }
            self.preserved.push(snapshot.payload.try_clone().unwrap());
            if self.public_loss {
                Err(ProviderArchiveError::PublicArtifact)
            } else {
                Ok(())
            }
        })
    }
    fn preserve_output<'a>(
        &'a mut self,
        kind: PublicOutputKind,
        _name: &'static str,
        output: &'a CommandOutputSpool,
    ) -> crate::execution::task_runtime::LocalBoxFuture<'a, Result<(), ProviderArchiveError>> {
        Box::pin(async move {
            assert_eq!(kind, self.expected_kind);
            assert_eq!(output.settlement().identity(), &self.runtime.identity());
            assert!(output.includes_stderr());
            let verifier = self
                .runtime
                .command(CommandPurpose::Verifier, vec!["verify".into()])
                .unwrap();
            assert!(matches!(
                self.runtime
                    .start(
                        verifier,
                        &Deadline::from_timeout(self.clock.clone(), Duration::from_secs(30))
                    )
                    .await,
                Err(TaskRuntimeError::Uncertain)
            ));
            if let Some(delay) = &self.delay {
                delay.advance_at(0);
            }
            if self.fail_output {
                return Err(ProviderArchiveError::Persistence);
            }
            if self.unavailable_output {
                return Err(ProviderArchiveError::Unavailable);
            }
            self.output.push(output.file().try_clone().unwrap());
            if self.public_loss {
                Err(ProviderArchiveError::PublicArtifact)
            } else {
                Ok(())
            }
        })
    }
    fn finish<'a>(
        &'a mut self,
        _observations: &'a ProviderArchiveObservations,
    ) -> crate::execution::task_runtime::LocalBoxFuture<'a, Result<(), ProviderArchiveError>> {
        Box::pin(async move {
            self.finished += 1;
            if self.fail_finish {
                Err(ProviderArchiveError::Persistence)
            } else if self.public_loss {
                Err(ProviderArchiveError::PublicArtifact)
            } else {
                Ok(())
            }
        })
    }
}

async fn open(fake: &FakeMechanism, clock: &Rc<dyn Clock>) -> (OpenedTask, Rc<EnvironmentReaper>) {
    let spec = ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: "sha256:fake-image".into(),
        workdir: "/original-work".into(),
        environment: BTreeMap::from([("HOME".into(), "/original-home".into())]),
        secret_environment: BTreeMap::new(),
        network_lease: "none".into(),
        user: Some("0".into()),
        cpus: None,
        memory_bytes: None,
        workspace: None,
    };
    // This mechanism reports a complete observed context, rather than composing
    // the spec's authoring inputs over backend defaults during admission.
    fake.set_context(crate::model::wire::task::runtime::TaskCommandContext {
        cwd: spec.workdir.clone(),
        environment: spec.environment.clone(),
        uid: 0,
        gid: 0,
        groups: vec![],
    });
    let reaper = EnvironmentReaper::new(clock.clone(), 16, 1_000_000_000);
    let factory = EvalTaskFactory::new(Rc::new(fake.clone()));
    let label = EnvLabel::new("provider-invocation-test").unwrap();
    let admitted = factory
        .admit(TaskAdmissionRequest {
            source_install: None,
            topology: None,
            spec: &spec,
            label: &label,
            task_id: "original-agent",
            execution: None,
            role: TaskRole::Agent,
        })
        .unwrap();
    let opened = factory
        .open_task(
            &admitted,
            EnvironmentOpenContext {
                reaper: &reaper,
                clock,
                label: &label,
                agent_deadline: None,
            },
            OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                clock.clone(),
                Duration::from_secs(2),
            )),
        )
        .await
        .unwrap();
    (opened, reaper)
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn original_invocation_carries_explicit_output_kind_without_filename_selection() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for kind in [
                PublicOutputKind::Generic,
                PublicOutputKind::ClaudeStreamJson,
            ] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    stdout: b"{\"type\":\"result\",\"total_cost_usd\":0.75}\n".to_vec(),
                    ..Default::default()
                });
                let mut selected = template();
                selected.output_kind = kind;
                selected.output_name = "same-name.txt";
                let mut invocation = selected.bind(opened.task.clone());
                invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                let cleanup = Deadline::from_timeout(clock.clone(), OPERATION_WAIT);
                let q = opened.task.quiesce_agent(&cleanup).await.unwrap();
                let mut sink = Sink::new(opened.task.clone(), &clock);
                sink.expected_kind = kind;
                let observed = invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap();
                assert_eq!(observed.output.unwrap().name, "same-name.txt");
                assert_eq!(sink.output.len(), 1);
                assert_eq!(fake.private_root_retirements(), 1);
                assert_eq!(fake.commands().len(), 2);
                opened
                    .task
                    .validate_quiesced_resources(&q, &cleanup)
                    .await
                    .unwrap();
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn protected_output_loss_withholds_complete_cli_artifact_without_losing_native_raw_or_retirement()
 {
    tokio::task::LocalSet::new()
        .run_until(async {
            for lost in [false, true] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    exit_code: 127,
                    stdout: b"received-prefix".to_vec(),
                    output_loss: crate::model::wire::task::protocol::CommandOutputLoss {
                        stdout: lost,
                        stderr: false,
                    },
                    ..Default::default()
                });
                let mut invocation = template().bind(opened.task.clone());
                let ran = invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                assert_eq!(
                    ran.output_loss,
                    Some(CommandOutputLoss {
                        stdout: lost,
                        stderr: false
                    })
                );
                assert_eq!(
                    ran.termination,
                    crate::model::wire::external_agent::ExternalTermination::Exited { code: 127 }
                );
                let root = invocation.root.as_ref().unwrap().path();
                fake.set_export_file(
                    format!("{root}/sessions/history"),
                    b"original-sdk-history".to_vec(),
                );
                fake.set_export_file(
                    format!("{root}/sessions-other/history"),
                    b"unselected sibling".to_vec(),
                );
                fake.set_export_file(
                    format!("{root}-other/sessions/history"),
                    b"foreign root".to_vec(),
                );
                let q = opened
                    .task
                    .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                    .await
                    .unwrap();
                let mut sink = Sink::new(opened.task.clone(), &clock);
                let observed = invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap();
                assert_eq!(observed.output.is_some(), !lost);
                assert_eq!(observed.incomplete_output.is_some(), lost);
                assert_eq!(sink.output.len(), usize::from(!lost));
                assert_eq!(sink.finished, 1);
                if lost {
                    let partial = observed.incomplete_output.as_ref().unwrap();
                    assert_eq!(partial.bytes, b"received-prefix".len() as u64);
                    assert!(partial.loss.stdout);
                    assert!(!partial.loss.stderr);
                }
                let raw = invocation.take_native_archives().unwrap();
                assert_eq!(raw.len(), 1);
                raw[0].1.validate_native_data().unwrap();
                assert!(raw[0].1.missing_paths.is_empty());
                assert_eq!(raw[0].1.members.len(), 2);
                assert_eq!(raw[0].1.members[0].member.path, "sessions");
                assert_eq!(
                    raw[0].1.members[0].member.kind,
                    crate::model::wire::task::protocol::MemberKind::Dir
                );
                assert_eq!(raw[0].1.members[1].member.path, "sessions/history");
                assert_eq!(fake.private_root_retirements(), 1);
                let mut bytes = [0; 20];
                let index = raw[0]
                    .1
                    .members
                    .iter()
                    .position(|member| {
                        member.member.kind == crate::model::wire::task::protocol::MemberKind::File
                    })
                    .unwrap();
                let count = raw[0].1.read_member_at(index, 0, &mut bytes).unwrap();
                assert_eq!(&bytes[..count], b"original-sdk-history");
                opened
                    .task
                    .validate_quiesced_resources(
                        &q,
                        &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                    )
                    .await
                    .unwrap();
                assert_eq!(fake.commands().len(), 2);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(not(unix))]
#[tokio::test(flavor = "current_thread")]
async fn unsupported_native_output_refuses_cli_without_losing_original_root_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let (opened, reaper) = open(&fake, &clock).await;
            opened.task.activate_agent(None).unwrap();
            fake.push_command(FakeCommand::default());
            let mut invocation = template().bind(opened.task.clone());
            assert_eq!(
                invocation
                    .run(&clock, &CancelLatch::new())
                    .await
                    .unwrap_err(),
                ProviderRunFailure::Runtime(TaskRuntimeError::Unsupported)
            );
            assert_eq!(fake.commands().len(), 1);
            assert!(fake.commands()[0].argv[2].contains("trusted-bootstrap"));
            assert!(invocation.root.is_some());
            assert!(invocation.cli_observation().is_none());
            assert!(invocation.cli_output.is_none());
            assert!(!opened.task.has_live_command());
            let cleanup = Deadline::from_timeout(clock.clone(), OPERATION_WAIT);
            let q = opened.task.quiesce_agent(&cleanup).await.unwrap();
            drop(invocation);
            opened
                .task
                .retire_private_resources(&q, &cleanup)
                .await
                .unwrap();
            opened
                .task
                .validate_quiesced_resources(&q, &cleanup)
                .await
                .unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            opened.guard.close().await.unwrap();
            assert_eq!(fake.private_root_retirements(), 1);
            reaper.drain().await;
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn bootstrap_success_then_authored_nonzero_retains_actual_outcome_and_original_context() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for code in [1, 17, 124, 126, 127, 137] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    exit_code: code,
                    stdout: b"actual-cli-output".to_vec(),
                    ..Default::default()
                });
                let mut invocation = template().bind(opened.task.clone());
                let ran = invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                assert_eq!(
                    ran.termination,
                    crate::model::wire::external_agent::ExternalTermination::Exited {
                        code: code as i32
                    }
                );
                assert_eq!(ran.outcome.stop, AgentStopReason::Submitted);
                assert_eq!(
                    ran.ordinary_failure().unwrap().kind,
                    crate::model::wire::trial::record::OrdinaryAgentFailureKind::OrdinaryExit
                );
                assert_eq!(&ran.output[..], b"actual-cli-output");
                let commands = fake.commands();
                assert_eq!(commands.len(), 2);
                for command in &commands {
                    assert_eq!(command.purpose, CommandPurpose::Agent);
                    assert_eq!(command.task, opened.task.identity().task_id);
                    assert_eq!(command.cwd, "/original-work");
                    assert_eq!(command.environment["HOME"], "/original-home");
                }
                assert_ne!(commands[0].command, commands[1].command);
                assert!(commands[0].argv[2].contains("trusted-bootstrap"));
                assert!(!commands[1].argv[2].contains("trusted-bootstrap"));
                assert!(commands[1].argv[2].contains(CLEAR_CARRIERS));
                assert!(commands[1].argv[2].ends_with("actual-cli"));
                assert_eq!(fake.installs().len(), 1);
                let q = opened
                    .task
                    .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                    .await
                    .unwrap();
                let mut sink = Sink::new(opened.task.clone(), &clock);
                let observed = invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap();
                assert_eq!(observed.selections[0].missing_paths, ["sessions"]);
                assert_eq!(sink.finished, 1);
                opened
                    .task
                    .validate_quiesced_resources(
                        &q,
                        &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                    )
                    .await
                    .unwrap();
                assert_eq!(fake.commands().len(), 2);
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn archive_faults_still_retire_original_root_without_replacing_actual_cli_fact() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for publication in [false, true] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    exit_code: 127,
                    ..Default::default()
                });
                let mut invocation = template().bind(opened.task.clone());
                let actual = invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                let q = opened
                    .task
                    .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                    .await
                    .unwrap();
                let mut sink = Sink::new(opened.task.clone(), &clock);
                sink.fail_preserve = !publication;
                sink.fail_finish = publication;
                let failure = invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap_err();
                assert_eq!(failure.capture, Some(ProviderArchiveError::Persistence));
                assert_eq!(failure.retirement, None);
                assert_eq!(sink.finished, usize::from(publication));
                assert_eq!(
                    failure.observations.selections[0].missing_paths,
                    ["sessions"]
                );
                opened
                    .task
                    .validate_quiesced_resources(
                        &q,
                        &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    actual.termination,
                    crate::model::wire::external_agent::ExternalTermination::Exited { code: 127 }
                );
                assert_eq!(fake.commands().len(), 2);
                assert!(matches!(
                    invocation.run(&clock, &CancelLatch::new()).await,
                    Err(ProviderRunFailure::Runtime(TaskRuntimeError::Phase))
                ));
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn optional_output_unavailable_keeps_native_parts_actual_cli_and_root_retirement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for hard_later in [false, true] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    exit_code: 127,
                    stdout: b"actual-cli".to_vec(),
                    ..Default::default()
                });
                let mut invocation = template().bind(opened.task.clone());
                let actual = invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                let q = opened
                    .task
                    .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                    .await
                    .unwrap();
                let mut sink = Sink::new(opened.task.clone(), &clock);
                sink.unavailable_output = true;
                sink.fail_preserve = hard_later;
                let failure = invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap_err();
                assert_eq!(
                    failure.capture,
                    Some(if hard_later {
                        ProviderArchiveError::Persistence
                    } else {
                        ProviderArchiveError::Unavailable
                    })
                );
                assert_eq!(failure.retirement, None);
                assert_eq!(failure.observations.unavailable_sources, ["native-cli.txt"]);
                assert_eq!(failure.observations.output.as_ref().unwrap().bytes, 10);
                assert_eq!(sink.finished, usize::from(!hard_later));
                assert_eq!(sink.preserved.len(), usize::from(!hard_later));
                opened
                    .task
                    .validate_quiesced_resources(
                        &q,
                        &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    actual.termination,
                    crate::model::wire::external_agent::ExternalTermination::Exited { code: 127 }
                );
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn original_raw_native_data_survives_public_projection_failure_and_sink_drop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let (opened, reaper) = open(&fake, &clock).await;
            opened.task.activate_agent(None).unwrap();
            fake.push_command(FakeCommand::default());
            fake.push_command(FakeCommand::default());
            let mut invocation = template().bind(opened.task.clone());
            invocation.run(&clock, &CancelLatch::new()).await.unwrap();
            assert_eq!(
                invocation.take_native_archives().err(),
                Some(TaskRuntimeError::Phase)
            );
            let source = format!("{}/sessions", invocation.root.as_ref().unwrap().path());
            fake.set_export_file(source, b"original raw native history".to_vec());
            let q = opened
                .task
                .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                .await
                .unwrap();
            let mut sink = Sink::new(opened.task.clone(), &clock);
            sink.fail_preserve = true;
            let failure = invocation
                .settle_quiesced_resources(&mut sink, &clock)
                .await
                .unwrap_err();
            assert_eq!(failure.capture, Some(ProviderArchiveError::Persistence));
            assert_eq!(failure.retirement, None);
            drop(sink);
            opened
                .task
                .validate_quiesced_resources(
                    &q,
                    &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                )
                .await
                .unwrap();
            let raw = invocation.take_native_archives().unwrap();
            assert_eq!(raw.len(), 1);
            let mut reader = raw[0].1.payload.try_clone().unwrap();
            std::io::Seek::rewind(&mut reader).unwrap();
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut reader, &mut bytes).unwrap();
            assert_eq!(bytes, b"original raw native history");
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(reader.metadata().unwrap().nlink(), 0);
            }
            assert!(invocation.take_native_archives().unwrap().is_empty());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_projection_delay_cannot_spend_original_native_capture_budget() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for at in [0, 2] {
                for public_loss in [false, true] {
                    let fake = FakeMechanism::new();
                    let sim = Rc::new(SimClock::new());
                    let clock: Rc<dyn Clock> = sim.clone();
                    let (opened, reaper) = open(&fake, &clock).await;
                    opened.task.activate_agent(None).unwrap();
                    fake.push_command(FakeCommand::default());
                    fake.push_command(FakeCommand {
                        exit_code: 127,
                        stdout: b"actual-cli".to_vec(),
                        ..Default::default()
                    });
                    let mut selected = template();
                    selected.archive_selections.extend([
                        ProviderArchiveSelection {
                            source: "supplement",
                            destination: "supplement",
                        },
                        ProviderArchiveSelection {
                            source: "tail",
                            destination: "tail",
                        },
                    ]);
                    let mut invocation = selected.bind(opened.task.clone());
                    let actual = invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                    let original = invocation.root.as_ref().unwrap().path();
                    for source in ["sessions", "supplement", "tail"] {
                        fake.set_export_file(
                            format!("{original}/{source}"),
                            format!("original-{source}").into_bytes(),
                        );
                    }
                    let q = opened
                        .task
                        .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                        .await
                        .unwrap();
                    let mut sink = Sink::new(opened.task.clone(), &clock);
                    sink.delay = Some(ProjectionDelay {
                        clock: sim.clone(),
                        at,
                    });
                    sink.public_loss = public_loss;
                    let observations = match invocation
                        .settle_quiesced_resources(&mut sink, &clock)
                        .await
                    {
                        Ok(observations) => {
                            assert!(!public_loss);
                            observations
                        }
                        Err(failure) => {
                            assert!(public_loss && failure.is_optional_public_loss());
                            assert_eq!(failure.retirement, None);
                            *failure.observations
                        }
                    };
                    assert_eq!(clock.now_ns(), 601_000_000_000);
                    assert_eq!(observations.selections.len(), 3);
                    assert_eq!(sink.preserved.len(), 3);
                    assert_eq!(sink.output.len(), 1);
                    assert_eq!(sink.finished, 1);
                    assert_eq!(fake.private_root_retirements(), 1);
                    opened
                        .task
                        .validate_quiesced_resources(
                            &q,
                            &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                        )
                        .await
                        .unwrap();
                    let raw = invocation.take_native_archives().unwrap();
                    assert_eq!(raw.len(), 3);
                    for (selection, archive) in raw {
                        archive.validate_native_data().unwrap();
                        let mut reader = archive.payload.try_clone().unwrap();
                        std::io::Seek::rewind(&mut reader).unwrap();
                        let mut bytes = Vec::new();
                        std::io::Read::read_to_end(&mut reader, &mut bytes).unwrap();
                        assert_eq!(bytes, format!("original-{}", selection.source).into_bytes());
                    }
                    assert_eq!(
                        actual.termination,
                        crate::model::wire::external_agent::ExternalTermination::Exited {
                            code: 127
                        }
                    );
                    assert_eq!(actual.outcome.stop, AgentStopReason::Submitted);
                    assert_eq!(fake.commands().len(), 2);
                    opened.guard.close().await.unwrap();
                    assert_eq!(fake.private_root_retirements(), 1);
                    reaper.drain().await;
                }
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_only_loss_preserves_all_raw_sources_but_never_downgrades_hard_retirement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (hard_later, retirement_fails) in [(false, false), (true, false), (false, true)] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand::default());
                fake.push_command(FakeCommand {
                    exit_code: 127,
                    stdout: b"original cli".to_vec(),
                    ..Default::default()
                });
                let mut selected = template();
                selected.archive_selections.push(ProviderArchiveSelection {
                    source: "supplement",
                    destination: "supplement",
                });
                let mut invocation = selected.bind(opened.task.clone());
                let actual = invocation.run(&clock, &CancelLatch::new()).await.unwrap();
                let root = invocation.root.as_ref().unwrap().path();
                fake.set_export_file(format!("{root}/sessions"), b"original history".to_vec());
                fake.set_export_file(
                    format!("{root}/supplement"),
                    b"original supplement".to_vec(),
                );
                let q = opened
                    .task
                    .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                    .await
                    .unwrap();
                let mut sink = Sink::new(opened.task.clone(), &clock);
                sink.public_loss = true;
                sink.fail_preserve = hard_later;
                fake.set_status_success(!retirement_fails);
                let failure = invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap_err();
                assert_eq!(
                    failure.is_optional_public_loss(),
                    !hard_later && !retirement_fails
                );
                assert_eq!(
                    failure.capture,
                    Some(if hard_later {
                        ProviderArchiveError::Persistence
                    } else {
                        ProviderArchiveError::PublicArtifact
                    })
                );
                assert_eq!(failure.retirement.is_some(), retirement_fails);
                assert_eq!(sink.finished, usize::from(!hard_later && !retirement_fails));
                assert!(failure.observations.unavailable_sources.is_empty());
                assert!(
                    failure
                        .observations
                        .public_artifact_failures
                        .contains(&"native-cli.txt")
                );
                assert!(invocation.cli_output.as_ref().unwrap().is_ok());
                assert_eq!(
                    actual.termination,
                    crate::model::wire::external_agent::ExternalTermination::Exited { code: 127 }
                );
                if retirement_fails {
                    assert!(invocation.take_native_archives().is_err());
                } else {
                    opened
                        .task
                        .validate_quiesced_resources(
                            &q,
                            &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                        )
                        .await
                        .unwrap();
                    let raw = invocation.take_native_archives().unwrap();
                    assert_eq!(
                        raw.len(),
                        2,
                        "all original RAW precedes any public projection failure"
                    );
                    for (_, archive) in raw {
                        archive.validate_native_data().unwrap();
                    }
                    if !hard_later {
                        assert_eq!(failure.observations.selections.len(), 2);
                        assert!(
                            failure
                                .observations
                                .public_artifact_failures
                                .contains(&"supplement")
                        );
                    }
                }
                assert_eq!(fake.commands().len(), 2);
                let _ = opened.guard.close().await;
                reaper.drain().await;
            }
        })
        .await;
}

#[test]
fn archive_debug_does_not_expose_original_paths_or_log_labels() {
    let observations = ProviderArchiveObservations {
        selections: vec![ProviderArchiveSelectionObservation {
            selection: ProviderArchiveSelection {
                source: "private-source-label",
                destination: "private-destination-label",
            },
            members: 0,
            bytes: 0,
            raw_links: 0,
            missing_paths: vec!["private-missing-path".into()],
            omitted_paths: vec!["private-omitted-path".into()],
        }],
        output: Some(ProviderOutputObservation {
            name: "private-cli-label",
            bytes: 1,
            includes_stderr: true,
            loss: Default::default(),
        }),
        incomplete_output: None,
        unavailable_sources: vec!["private-unavailable-label"],
        public_artifact_failures: vec!["private-publication-label"],
    };
    let failure = ProviderArchiveFailure {
        capture: Some(ProviderArchiveError::Unavailable),
        retirement: None,
        observations: Box::new(observations),
    };
    let debug = format!("{failure:?}");
    assert!(!debug.contains("private-"));
}

#[tokio::test(flavor = "current_thread")]
async fn every_settled_bootstrap_nonzero_is_setup_failure_without_cli_or_native_outcome() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for code in [1, 126, 127] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                fake.push_command(FakeCommand {
                    exit_code: code,
                    stdout: b"not startup authority".to_vec(),
                    ..Default::default()
                });
                let mut invocation = template().bind(opened.task.clone());
                let result = invocation.run(&clock, &CancelLatch::new()).await;
                assert_eq!(result.unwrap_err(), ProviderRunFailure::Setup);
                assert_eq!(fake.commands().len(), 1);
                assert!(!opened.task.has_live_command());
                assert!(matches!(
                    ProviderRunFailure::Setup.into_agent_phase(),
                    crate::runs::trial::AgentPhaseOutcome::ExecutionFailure(_)
                ));
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_allowance_expiry_during_bootstrap_is_settled_ordinary_timeout_without_outcome() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let (opened, reaper) = open(&fake, &clock).await;
            let allowance = ClockDeadline::from_started(clock.clone(), 0, 100);
            opened.task.activate_agent(Some(allowance)).unwrap();
            fake.push_command(FakeCommand {
                is_held: true,
                ..Default::default()
            });
            let cancellation = CancelLatch::new();
            let mut invocation = template().bind(opened.task.clone());
            let run = invocation.run(&clock, &cancellation);
            let advance = async {
                while fake.commands().is_empty() {
                    tokio::task::yield_now().await;
                }
                sim.advance_to(100);
            };
            let (result, ()) = tokio::join!(run, advance);
            assert_eq!(result.unwrap_err(), ProviderRunFailure::AgentTimeout);
            assert_eq!(fake.commands().len(), 1);
            assert!(!opened.task.has_live_command());
            assert!(matches!(
                ProviderRunFailure::AgentTimeout.into_agent_phase(),
                crate::runs::trial::AgentPhaseOutcome::OrdinaryFailure { outcome: None, .. }
            ));
            assert!(
                invocation.root.is_some(),
                "original live owner survives timeout return"
            );
            let q = opened
                .task
                .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                .await
                .unwrap();
            #[cfg(unix)]
            {
                let mut sink = Sink::new(opened.task.clone(), &clock);
                invocation
                    .settle_quiesced_resources(&mut sink, &clock)
                    .await
                    .unwrap();
                assert_eq!(sink.finished, 1);
            }
            #[cfg(not(unix))]
            {
                drop(invocation);
                opened
                    .task
                    .retire_private_resources(
                        &q,
                        &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                    )
                    .await
                    .unwrap();
                assert_eq!(fake.private_root_retirements(), 1);
            }
            opened
                .task
                .validate_quiesced_resources(
                    &q,
                    &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                )
                .await
                .unwrap();
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_before_or_during_bootstrap_never_starts_cli_or_becomes_timeout() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for before in [true, false] {
                let fake = FakeMechanism::new();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let (opened, reaper) = open(&fake, &clock).await;
                opened.task.activate_agent(None).unwrap();
                let cancellation = CancelLatch::new();
                fake.push_command(FakeCommand {
                    is_held: true,
                    ..Default::default()
                });
                if before {
                    cancellation.fire(CancelSource::Operator);
                }
                let mut invocation = template().bind(opened.task.clone());
                let run = invocation.run(&clock, &cancellation);
                let cancel = async {
                    if !before {
                        while fake.commands().is_empty() {
                            tokio::task::yield_now().await;
                        }
                        cancellation.fire(CancelSource::Operator);
                    }
                };
                let (result, ()) = tokio::join!(run, cancel);
                assert_eq!(
                    result.unwrap_err(),
                    ProviderRunFailure::Cancelled(CancelSource::Operator)
                );
                assert_eq!(fake.commands().len(), usize::from(!before));
                assert!(invocation.cli_output.is_none());
                assert!(invocation.cli_observation().is_none());
                assert!(!opened.task.has_live_command());
                opened.guard.close().await.unwrap();
                reaper.drain().await;
            }
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn cancelled_started_cli_retains_qualified_original_output_before_retirement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let (opened, reaper) = open(&fake, &clock).await;
            opened.task.activate_agent(None).unwrap();
            fake.push_command(FakeCommand::default());
            fake.push_command(FakeCommand {
                stdout: b"partial native cli output".to_vec(),
                stderr: b"partial native cli error".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let cancellation = CancelLatch::new();
            let mut invocation = template().bind(opened.task.clone());
            let run = invocation.run(&clock, &cancellation);
            let cancel = async {
                loop {
                    if fake.commands().len() == 2
                        && opened
                            .task
                            .active_session()
                            .is_some_and(|session| session.has_started())
                    {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                cancellation.fire(CancelSource::Operator);
            };
            let (result, ()) = tokio::join!(run, cancel);
            assert_eq!(
                result.unwrap_err(),
                ProviderRunFailure::Cancelled(CancelSource::Operator)
            );
            let facts = invocation.cli_observation().unwrap();
            assert_eq!(
                facts.diagnostic.state,
                CommandState::Settled {
                    exit_code: 137,
                    cause: SettlementCause::Cancelled
                }
            );
            assert!(facts.loss.is_empty());
            assert_eq!(
                facts.diagnostic.raw_output_bytes,
                b"partial native cli outputpartial native cli error".len() as u64
            );
            let output = invocation.cli_output.as_ref().unwrap().as_ref().unwrap();
            assert_eq!(output.settlement().identity(), &opened.task.identity());
            assert!(output.includes_stderr());
            assert!(!opened.task.has_live_command());
            let q = opened
                .task
                .quiesce_agent(&Deadline::from_timeout(clock.clone(), OPERATION_WAIT))
                .await
                .unwrap();
            let mut sink = Sink::new(opened.task.clone(), &clock);
            let observations = invocation
                .settle_quiesced_resources(&mut sink, &clock)
                .await
                .unwrap();
            let expected = b"partial native cli outputpartial native cli error";
            assert_eq!(observations.output.unwrap().bytes, expected.len() as u64);
            assert_eq!(sink.output.len(), 1);
            use std::os::unix::fs::FileExt;
            let mut bytes = vec![0; expected.len()];
            assert_eq!(sink.output[0].read_at(&mut bytes, 0).unwrap(), bytes.len());
            assert_eq!(bytes, expected);
            assert_eq!(sink.finished, 1);
            opened
                .task
                .validate_quiesced_resources(
                    &q,
                    &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                )
                .await
                .unwrap();
            assert_eq!(fake.commands().len(), 2);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn bootstrap_and_cli_share_one_original_absolute_allowance() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let (opened, reaper) = open(&fake, &clock).await;
            opened
                .task
                .activate_agent(Some(ClockDeadline::from_started(clock.clone(), 0, 100)))
                .unwrap();
            for _ in 0..2 {
                fake.push_command(FakeCommand {
                    is_held: true,
                    ..Default::default()
                });
            }
            let cancellation = CancelLatch::new();
            let mut invocation = template().bind(opened.task.clone());
            let run = invocation.run(&clock, &cancellation);
            let advance = async {
                while fake.commands().is_empty() {
                    tokio::task::yield_now().await;
                }
                sim.advance_to(40);
                fake.release();
                while fake.commands().len() < 2 {
                    tokio::task::yield_now().await;
                }
                let retained = opened.task.agent_allowance().unwrap().unwrap();
                assert_eq!(retained.started_ns(), 0);
                assert_eq!(retained.timeout_ns(), 100);
                assert_eq!(retained.remaining_ns(), Some(60));
                sim.advance_to(100);
            };
            let (result, ()) = tokio::join!(run, advance);
            let ran = result.unwrap();
            assert_eq!(
                ran.termination,
                crate::model::wire::external_agent::ExternalTermination::WallTime
            );
            assert_eq!(ran.outcome.ledger.wall_time_ns, 100);
            assert_eq!(fake.commands().len(), 2);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn expired_allowance_and_between_phase_cancel_do_not_launch_or_fabricate_outcomes() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let (opened, reaper) = open(&fake, &clock).await;
            opened
                .task
                .activate_agent(Some(ClockDeadline::from_started(clock.clone(), 0, 100)))
                .unwrap();
            let context = opened.task.command_context().unwrap();
            let root = opened
                .task
                .prepare_private_root(
                    InstallRequest {
                        root: "/tmp/between-phase-original".into(),
                        uid: context.uid,
                        gid: context.gid,
                        members: Vec::new(),
                        replace_directories: Vec::new(),
                    },
                    Box::new(tokio::io::empty()),
                    &Deadline::from_timeout(clock.clone(), OPERATION_WAIT),
                )
                .await
                .unwrap();
            let installs = fake.installs().len();
            assert_eq!(installs, 1);
            fake.push_command(FakeCommand::default());
            // Exercise the same execution entrance immediately between settled preparation
            // and CLI admission, with the actual original cancellation latch and root.
            execute(
                &opened.task,
                &root,
                vec!["bootstrap".into()],
                &clock,
                &CancelLatch::new(),
                None,
                None,
            )
            .await
            .unwrap();
            let cancellation = CancelLatch::new();
            cancellation.fire(CancelSource::Operator);
            assert_eq!(
                execute(
                    &opened.task,
                    &root,
                    vec!["cli".into()],
                    &clock,
                    &cancellation,
                    None,
                    None,
                )
                .await
                .unwrap_err(),
                ProviderRunFailure::Cancelled(CancelSource::Operator)
            );
            assert_eq!(fake.commands().len(), 1);
            sim.advance_to(100);
            let mut invocation = template().bind(opened.task.clone());
            let result = invocation.run(&clock, &CancelLatch::new()).await;
            assert_eq!(result.unwrap_err(), ProviderRunFailure::AgentTimeout);
            assert_eq!(
                fake.installs().len(),
                installs,
                "expired invocation cannot install another root"
            );
            assert_eq!(fake.commands().len(), 1);
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn transfer_expiry_or_failed_status_remains_hard_with_no_bootstrap_or_cli() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for expiry in [true, false] {
                let fake = FakeMechanism::new();
                let sim = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = sim.clone();
                let (opened, reaper) = open(&fake, &clock).await;
                opened
                    .task
                    .activate_agent(Some(ClockDeadline::from_started(clock.clone(), 0, 100)))
                    .unwrap();
                let initial = fake.attachments();
                if expiry {
                    fake.hold_attach(true);
                } else {
                    let mut ready = Vec::new();
                    crate::model::wire::task::protocol::write_frame(
                        &mut ready,
                        crate::model::wire::task::protocol::FrameKind::PrivateRootReady,
                        &[],
                    )
                    .unwrap();
                    fake.set_next_transport(crate::execution::task_runtime::HelperTransport {
                        input: Box::new(tokio::io::sink()),
                        output: Box::new(std::io::Cursor::new(ready)),
                        stderr: Box::new(tokio::io::empty()),
                        completion: Box::pin(async {
                            Ok(crate::model::wire::task::runtime::HelperExit { is_success: false })
                        }),
                        custody: Box::new(()),
                    });
                }
                let cancellation = CancelLatch::new();
                let mut invocation = template().bind(opened.task.clone());
                let run = invocation.run(&clock, &cancellation);
                let advance = async {
                    if expiry {
                        while fake.attachments() == initial {
                            tokio::task::yield_now().await;
                        }
                        sim.advance_to(100);
                    }
                };
                let (result, ()) = tokio::join!(run, advance);
                assert!(matches!(result, Err(ProviderRunFailure::Runtime(_))));
                assert!(fake.commands().is_empty());
                assert!(opened.task.has_live_command());
                if expiry {
                    let closing = opened.guard.close();
                    let release = async {
                        while !matches!(
                            opened.task.command_context(),
                            Err(TaskRuntimeError::Closed)
                        ) {
                            tokio::task::yield_now().await;
                        }
                        fake.hold_attach(false);
                    };
                    let (closed, ()) = tokio::join!(closing, release);
                    closed.unwrap();
                    assert!(
                        fake.installs().is_empty(),
                        "original close prevents the late Install send"
                    );
                } else {
                    assert!(
                        opened.guard.close().await.is_err(),
                        "failed original helper cannot qualify private-root cleanup"
                    );
                }
                assert!(fake.commands().is_empty());
                assert_eq!(fake.deletes(), 1);
                reaper.drain().await;
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn missing_bootstrap_terminal_remains_hard_and_fenced_not_setup_or_ordinary_timeout() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let (opened, reaper) = open(&fake, &clock).await;
            opened.task.activate_agent(None).unwrap();
            fake.push_command(FakeCommand {
                omit_terminal: true,
                ..Default::default()
            });
            let mut invocation = template().bind(opened.task.clone());
            let result = invocation.run(&clock, &CancelLatch::new()).await;
            assert!(matches!(result, Err(ProviderRunFailure::Runtime(_))));
            assert_eq!(fake.commands().len(), 1);
            assert!(opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}
