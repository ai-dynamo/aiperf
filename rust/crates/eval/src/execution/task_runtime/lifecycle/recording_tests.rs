// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Durable recording through the real factory, guard and provider callback boundaries.

use super::custody_tests::loose_spec;
use super::*;
use crate::execution::task_runtime::{HelperTransport, test_support::FakeMechanism};
use crate::model::wire::task::resource_custody::TaskResourceCustodyEventV1 as Event;
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperMode, TaskRole, TrialExecutionContext,
};
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim_body;
use aiperf_workloads::agent::api::environment::{EnvLabel, EnvironmentReaper};
use std::{collections::VecDeque, fs::File, path::PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    IntentAppend,
    ObservationAppend,
    RefusalAppend,
    DeleteIntentAppend,
    ReleaseAppend,
}

#[derive(Default)]
struct Qualification {
    site: Option<&'static str>,
    error: Option<TaskRuntimeError>,
    has_foreign_identity: bool,
    requires_original_scope: bool,
    replacement: RefCell<Option<Rc<dyn std::any::Any>>>,
    pause: RefCell<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
}

struct RecordingMechanism {
    qualification: Qualification,
    fake: FakeMechanism,
    root: PathBuf,
    fault: Fault,
    refusals: RefCell<VecDeque<TaskRuntimeError>>,
    creates: Cell<usize>,
    deletes: Cell<usize>,
    retirements: Cell<usize>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedEvent {
    schema: String,
    sequence: u64,
    event: Event,
}

impl RecordingMechanism {
    fn trace(&self) -> Vec<Event> {
        std::fs::read_to_string(self.root.join("task-custody.jsonl"))
            .unwrap()
            .lines()
            .enumerate()
            .map(|(index, line)| {
                let record: RecordedEvent = serde_json::from_str(line).unwrap();
                assert_eq!(record.schema, "aiperf.eval.task-custody/1");
                assert_eq!(record.sequence, index as u64);
                record.event
            })
            .collect()
    }

    fn break_journal(&self) {
        let original = self.root.join("task-custody.jsonl");
        let retained = self.root.join("held-custody.jsonl");
        assert!(original.is_file());
        assert!(!retained.exists());
        std::fs::rename(original, retained).unwrap();
    }
}

impl TaskMechanism for RecordingMechanism {
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        self.fake.set_command_context_base(TaskContextRequest {
            user: TaskUserResolution::Lookup("0".into()),
            cwd: "/work".into(),
            environment: Default::default(),
            home_policy: TaskHomePolicy::Preserve,
        });
        self.fake.admit(request)
    }
    fn qualify_preparation<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        scope: Option<&'a crate::execution::task_custody::recording::TaskResourceAdmissionScope>,
    ) -> LocalBoxFuture<'a, Result<PreparedTaskOpen, TaskRuntimeError>> {
        Box::pin(async move {
            if self.qualification.requires_original_scope {
                let retained = scope.ok_or(TaskRuntimeError::Identity)?.retain()?;
                retained.revalidate()?;
                assert_eq!(retained.role(), open.role);
                assert_eq!(retained.execution().profile, "model");
                assert_eq!(retained.execution().task, "task");
                retained.with_directory(|directory| {
                    assert!(directory.metadata().unwrap().is_dir());
                    assert_eq!(self.trace().len(), 1, "scope arrives before create intent");
                    Ok(())
                })?;
            }
            let pause = self.qualification.pause.borrow_mut().take();
            if let Some((reached, release)) = pause {
                let _ = reached.send(());
                release.await.map_err(|_| TaskRuntimeError::Transport)?;
            }
            if let Some(error) = self.qualification.error {
                return Err(error);
            }
            let mut qualified = open.clone();
            if let Some(replacement) = self.qualification.replacement.borrow_mut().take() {
                qualified.provider = replacement;
            }
            if let Some(site) = self.qualification.site {
                qualified.identity.site = site.into();
            }
            if self.qualification.has_foreign_identity {
                qualified.identity.task_id.push_str("-foreign");
            }
            Ok(qualified)
        })
    }
    fn retire_preparation(
        &self,
        retirement: TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        assert!(retirement._accounted_prefix.is_some());
        assert!(matches!(
            self.trace().last(),
            Some(
                Event::Binding { .. }
                    | Event::Released { .. }
                    | Event::CreateRefused { .. }
                    | Event::CreateNotStarted { .. }
            )
        ));
        self.retirements.set(self.retirements.get() + 1);
        self.fake.retire_preparation(retirement)
    }
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<crate::model::wire::task::runtime::TaskPathProtections, TaskRuntimeError> {
        self.fake.path_protections(target)
    }
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        let ordinal = self.creates.get() as u64;
        assert_eq!(
            self.retirements.get(),
            0,
            "a refused retry cannot retire its preparation"
        );
        assert!(
            matches!(self.trace().last(), Some(Event::CreateIntent { ordinal: actual, identity, .. }) if *actual == ordinal && identity == &open.identity)
        );
        self.creates.set(self.creates.get() + 1);
        Box::pin(async move {
            let refusal = self.refusals.borrow_mut().pop_front();
            if let Some(error) = refusal {
                if self.fault == Fault::RefusalAppend {
                    self.break_journal();
                }
                return Err(error);
            }
            let observed = self.fake.create(open).await?;
            if self.fault == Fault::ObservationAppend {
                self.break_journal();
            }
            Ok(observed)
        })
    }
    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        assert!(
            matches!(self.trace().last(), Some(Event::Observed { identity, .. }) if identity == target)
        );
        self.fake.command_context_base(target)
    }
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.fake.inspect(target)
    }
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.fake.open_helper_stream(target, mode)
    }
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        if !matches!(
            self.fault,
            Fault::ObservationAppend | Fault::DeleteIntentAppend
        ) {
            assert!(
                matches!(self.trace().last(), Some(Event::DeleteRequested { identity, .. }) if identity == target)
            );
        }
        self.deletes.set(self.deletes.get() + 1);
        Box::pin(async move {
            let observation = self.fake.delete(target).await?;
            assert!(observation.is_absent);
            if self.fault == Fault::ReleaseAppend {
                self.break_journal();
            }
            Ok(observation)
        })
    }
}

#[tokio::test]
async fn provider_qualification_precedes_original_create_intent_and_rejects_foreign_identity() {
    tokio::task::LocalSet::new().run_until(async {
        for mode in 0..4 {
            let replacement: Rc<dyn std::any::Any> = Rc::new("qualified preparation");
            let qualified_provider = Rc::downgrade(&replacement);
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext { profile: "model".into(), task: "task".into(), repetition_index: 0, trial: 0, generation: 1 };
            let recorder = TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier).unwrap();
            let mechanism = Rc::new(RecordingMechanism {
                qualification: Qualification {
                    site: Some("qualified-site"),
                    error: (mode == 1).then_some(TaskRuntimeError::Transport),
                    has_foreign_identity: mode == 2,
                    requires_original_scope: true,
                    replacement: RefCell::new(Some(replacement)),
                    ..Default::default()
                },
                fake: FakeMechanism::new(), root: root.path().to_owned(), fault: Fault::None,
                refusals: RefCell::new(VecDeque::new()), creates: Cell::new(0), deletes: Cell::new(0), retirements: Cell::new(0),
            });
            let factory = EvalTaskFactory::new(mechanism.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("qualified-task").unwrap();
            let prepared = factory.admit(TaskAdmissionRequest { source_install: None, topology: None, spec: &spec, label: &label, task_id: "qualified-task", execution: Some(&execution), role: TaskRole::Verifier }).unwrap();
            assert_eq!(prepared.identity.site, "local");
            assert!(matches!(mechanism.trace().as_slice(), [Event::Binding { .. }]));
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let result = factory.open_task(&prepared, EnvironmentOpenContext { reaper: &reaper, clock: &clock, label: &label, agent_deadline: None }, OpenTaskBudget::CurrentV1(Deadline::from_timeout(clock.clone(), Duration::from_secs(5)))).await;
            if mode == 0 || mode == 3 {
                let opened = result.unwrap();
                assert_eq!(opened.task.identity().site, "qualified-site");
                assert!(matches!(&mechanism.trace()[1], Event::CreateIntent { identity, .. } if identity.site == "qualified-site"));
                let runtime = (mode == 0).then(|| opened.task.clone());
                drop(opened.task);
                drop(opened.windows);
                drop(prepared);
                assert!(qualified_provider.upgrade().is_some(), "original guard retains the actual qualifier replacement");
                opened.guard.close().await.unwrap();
                assert_eq!(qualified_provider.upgrade().is_some(), runtime.is_some(), "live runtime retains its original preparation after guard close");
                drop(runtime);
                assert!(qualified_provider.upgrade().is_none());
                assert_eq!(mechanism.creates.get(), 1);
                assert_eq!(mechanism.deletes.get(), 1);
            } else {
                assert_eq!(result.err(), Some(if mode == 1 { TaskRuntimeError::Transport } else { TaskRuntimeError::Identity }));
                assert!(matches!(mechanism.trace().as_slice(), [Event::Binding { .. }]));
                assert_eq!(mechanism.creates.get(), 0);
                assert_eq!(mechanism.deletes.get(), 0);
            }
            reaper.drain().await;
            assert_eq!(mechanism.retirements.get(), 1);
            assert_eq!(recorder.snapshot().unwrap().history.unresolved_resources().count(), 0);
            assert_eq!(reaper.leaked_environments(), 0);
        }
    }).await;
}

#[tokio::test]
async fn provider_qualification_uses_original_open_deadline_and_observer_cancellation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (is_ready_v2, expires) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let root = tempfile::tempdir().unwrap();
                let directory = File::open(root.path()).unwrap();
                let execution = TrialExecutionContext {
                    profile: "model".into(),
                    task: "task".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 1,
                };
                let recorder = TaskResourceCustodyRecorder::create_new(
                    &directory,
                    execution.clone(),
                    TaskRole::Verifier,
                )
                .unwrap();
                let (reached, observed) = oneshot::channel();
                let (release, held) = oneshot::channel();
                let mechanism = Rc::new(RecordingMechanism {
                    qualification: Qualification {
                        pause: RefCell::new(Some((reached, held))),
                        ..Default::default()
                    },
                    fake: FakeMechanism::new(),
                    root: root.path().to_owned(),
                    fault: Fault::None,
                    refusals: RefCell::new(VecDeque::new()),
                    creates: Cell::new(0),
                    deletes: Cell::new(0),
                    retirements: Cell::new(0),
                });
                let factory =
                    EvalTaskFactory::new(mechanism.clone()).with_resource_custody(recorder);
                let spec = loose_spec();
                let label = EnvLabel::new("qualifying-task").unwrap();
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "qualifying-task",
                        execution: Some(&execution),
                        role: TaskRole::Verifier,
                    })
                    .unwrap();
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock: Rc<dyn Clock> = sim.clone();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
                let admission = Deadline::from_timeout(clock.clone(), Duration::from_nanos(100));
                let budget = if is_ready_v2 {
                    OpenTaskBudget::ReadyV2 {
                        admission_wait: admission,
                        provision_timeout: Duration::from_secs(20),
                    }
                } else {
                    OpenTaskBudget::CurrentV1(admission)
                };
                let pending = factory.open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    budget,
                );
                observed.await.unwrap();
                assert_eq!(mechanism.creates.get(), 0);
                if expires {
                    sim.advance_to(100);
                    // The unpolled observer sees expiry first. CurrentV1 keeps
                    // its original uncertainty contract; ReadyV2 waits for the
                    // same owner's cleanup before reporting admission expiry.
                    let expected = if is_ready_v2 {
                        TaskRuntimeError::AdmissionExhausted
                    } else {
                        TaskRuntimeError::Uncertain
                    };
                    assert_eq!(pending.await.err(), Some(expected));
                } else {
                    drop(pending);
                }
                reaper.drain().await;
                assert_eq!(mechanism.retirements.get(), 1);
                assert!(release.send(()).is_err());
                assert!(matches!(
                    mechanism.trace().as_slice(),
                    [Event::Binding { .. }]
                ));
                assert_eq!(mechanism.creates.get(), 0);
                assert_eq!(mechanism.deletes.get(), 0);
                assert_eq!(reaper.leaked_environments(), 0);
            }
        })
        .await;
}

#[tokio::test]
async fn shared_fault_during_context_preparation_prevents_the_next_helper() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Verifier,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            fake.hold_context(true);
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("faulted-context").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "faulted-context",
                    execution: Some(&execution),
                    role: TaskRole::Verifier,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let mut open = factory.open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                    clock.clone(),
                    Duration::from_secs(5),
                )),
            );
            tokio::select! {
                _ = &mut open => panic!("held context returned"),
                _ = async { while fake.contexts() == 0 { tokio::task::yield_now().await; } } => {},
            }
            std::fs::rename(
                root.path().join("task-custody.jsonl"),
                root.path().join("held-custody.jsonl"),
            )
            .unwrap();
            assert!(recorder.snapshot().is_err());
            fake.hold_context(false);
            assert!(matches!(open.await, Err(TaskRuntimeError::Uncertain)));
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.contexts(), 1);
            assert_eq!(fake.attachments(), 0);
            assert_eq!(fake.deletes(), 1);
            assert_eq!(fake.deleted_targets()[0].generation, "fake-generation-1");
            // Physical absence cannot erase the failed durable close accounting.
            assert_eq!(reaper.leaked_environments(), 1);
        })
        .await;
}

#[tokio::test]
async fn shared_fault_during_successor_base_lookup_prevents_the_next_helper() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("faulted-context").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "faulted-context",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let mut opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let boundary = opened.task.quiesce_agent(&limit).await.unwrap();
            assert_eq!(fake.contexts(), 1);
            let attachments = fake.attachments();
            fake.hold_context(true);
            let mut advance = Box::pin(opened.windows.advance(
                boundary,
                crate::execution::task_runtime::TaskWindowInputs::default(),
                &limit,
            ));
            tokio::select! {
                _ = &mut advance => panic!("held successor base returned"),
                _ = async { while fake.contexts() == 1 { tokio::task::yield_now().await; } } => {},
            }
            std::fs::rename(
                root.path().join("task-custody.jsonl"),
                root.path().join("held-custody.jsonl"),
            )
            .unwrap();
            assert!(recorder.snapshot().is_err());
            fake.hold_context(false);
            assert!(matches!(advance.await, Err(TaskRuntimeError::Uncertain)));
            assert_eq!(
                fake.attachments(),
                attachments,
                "fault prevents successor Resolve"
            );
            assert!(
                !opened.task.has_live_command(),
                "metadata failure starts no helper"
            );
            assert!(matches!(
                opened.task.command_context(),
                Err(TaskRuntimeError::Uncertain)
            ));
            assert!(opened.guard.close().await.is_err());
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.contexts(), 2);
            assert_eq!(fake.attachments(), attachments);
            assert_eq!(fake.deletes(), 1);
            assert_eq!(fake.deleted_targets()[0].generation, "fake-generation-1");
            // Physical absence cannot erase the failed durable close accounting.
            assert_eq!(reaper.leaked_environments(), 1);
        })
        .await;
}

#[tokio::test]
async fn faulted_live_protocol_refuses_new_input_without_losing_eof_settlement_or_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_agent_protocol_support(true);
            fake.push_command(crate::execution::task_runtime::test_support::FakeCommand {
                stdout: b"ready\n".to_vec(),
                is_interactive: true,
                is_held: true,
                ..Default::default()
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("faulted-protocol").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "faulted-protocol",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(deadline.clone()),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let mut command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["driver".into()],
                )
                .unwrap();
            command.lifetime = Some(Duration::from_secs(60));
            let mut session = opened
                .task
                .start_agent_protocol(command, &deadline)
                .await
                .unwrap();
            assert_eq!(
                session.read_stdout(Duration::from_secs(1)).await.unwrap(),
                b"ready\n"
            );
            session
                .write_stdin(b"before\n", Duration::from_secs(1))
                .await
                .unwrap();
            assert_eq!(
                session.read_stdout(Duration::from_secs(1)).await.unwrap(),
                b"before\n"
            );
            std::fs::rename(
                root.path().join("task-custody.jsonl"),
                root.path().join("held-custody.jsonl"),
            )
            .unwrap();
            assert!(recorder.snapshot().is_err());
            assert!(matches!(
                session
                    .write_stdin(b"after\n", Duration::from_secs(1))
                    .await,
                Err(TaskRuntimeError::Uncertain)
            ));
            session.close_stdin(Duration::from_secs(1)).await.unwrap();
            fake.release();
            let settled = session.wait_terminal(Duration::from_secs(1)).await.unwrap();
            assert_eq!(settled.identity(), &opened.task.identity());
            assert_eq!(
                settled.state(),
                crate::model::wire::task::runtime::CommandState::Exited { exit_code: 0 }
            );
            assert_eq!(fake.commands().len(), 1);
            assert_eq!(fake.stops(), 0);
            assert!(opened.guard.close().await.is_err());
            reaper.drain().await;
            assert_eq!(fake.deletes(), 1);
            // Failed release recording remains an unsuccessful close, not a pass.
            assert_eq!(reaper.leaked_environments(), 1);
        })
        .await;
}

#[test]
fn definite_refusals_close_their_ordinal_before_retry_and_failed_recording_fences_retry() {
    for error in [
        TaskRuntimeError::PermanentCreateRejection,
        TaskRuntimeError::DefiniteCreateRejection,
        TaskRuntimeError::CreateThrottled,
    ] {
        for fault in [Fault::None, Fault::RefusalAppend] {
            let timeline = Rc::new(SimClock::new());
            drive_sim_body(timeline.clone(), async {
                let root = tempfile::tempdir().unwrap();
                let directory = File::open(root.path()).unwrap();
                let execution = TrialExecutionContext {
                    profile: "model".into(),
                    task: "task".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 1,
                };
                let recorder = TaskResourceCustodyRecorder::create_new(
                    &directory,
                    execution.clone(),
                    TaskRole::Verifier,
                )
                .unwrap();
                let mechanism = Rc::new(RecordingMechanism {
                    qualification: Qualification::default(),
                    fake: FakeMechanism::new(),
                    root: root.path().to_owned(),
                    fault,
                    refusals: RefCell::new(VecDeque::from([error])),
                    creates: Cell::new(0),
                    deletes: Cell::new(0),
                    retirements: Cell::new(0),
                });
                let factory =
                    EvalTaskFactory::new(mechanism.clone()).with_resource_custody(recorder.clone());
                let spec = loose_spec();
                let label = EnvLabel::new("refused-task").unwrap();
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "refused-task",
                        execution: Some(&execution),
                        role: TaskRole::Verifier,
                    })
                    .unwrap();
                let clock: Rc<dyn Clock> = timeline.clone();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
                let opened = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::ReadyV2 {
                            admission_wait: Deadline::from_timeout(
                                clock.clone(),
                                Duration::from_secs(5),
                            ),
                            provision_timeout: Duration::from_secs(5),
                        },
                    )
                    .await;
                let has_retry =
                    fault == Fault::None && error != TaskRuntimeError::PermanentCreateRejection;
                if has_retry {
                    opened.unwrap().guard.close().await.unwrap();
                } else {
                    assert!(opened.is_err());
                }
                reaper.drain().await;
                assert_eq!(
                    mechanism.retirements.get(),
                    usize::from(fault == Fault::None)
                );
                assert_eq!(mechanism.creates.get(), 1 + usize::from(has_retry));
                assert_eq!(mechanism.deletes.get(), usize::from(has_retry));
                assert_eq!(mechanism.fake.contexts(), usize::from(has_retry));
                assert_eq!(mechanism.fake.attachments(), usize::from(has_retry));
                if fault == Fault::RefusalAppend {
                    assert!(recorder.is_faulted());
                    let retained =
                        std::fs::read_to_string(root.path().join("held-custody.jsonl")).unwrap();
                    let events: Vec<Event> = retained
                        .lines()
                        .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                        .collect();
                    assert!(matches!(
                        events.as_slice(),
                        [
                            Event::Binding { .. },
                            Event::CreateIntent { ordinal: 0, .. }
                        ]
                    ));
                } else {
                    let events = mechanism.trace();
                    assert!(matches!(events[2], Event::CreateRefused { ordinal: 0, .. }));
                    if has_retry {
                        assert!(matches!(events[3], Event::CreateIntent { ordinal: 1, .. }));
                    }
                    assert_eq!(
                        recorder
                            .snapshot()
                            .unwrap()
                            .history
                            .unresolved_resources()
                            .count(),
                        0
                    );
                }
                assert_eq!(reaper.leaked_environments(), 0);
                assert_eq!(timeline.now_ns(), if has_retry { 25_000_000 } else { 0 });
            });
        }
    }
}

#[tokio::test]
async fn admission_before_sync_keeps_original_provision_deadline() {
    tokio::task::LocalSet::new().run_until(async {
        for finish_ns in [28_000_000_000, 30_000_000_000] {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext { profile: "model".into(), task: "task".into(), repetition_index: 0, trial: 0, generation: 1 };
            let recorder = TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier).unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let jumped = Rc::new(Cell::new(false));
            recorder.set_after_append_hook({ let sim = sim.clone(); let jumped = jumped.clone(); move |event| {
                if matches!(event, Event::Observed { .. }) {
                    assert!(!jumped.replace(true));
                    assert_eq!(sim.now_ns(), 9_000_000_000);
                    sim.advance_to(12_000_000_000);
                }
            }}).unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest { user: TaskUserResolution::Lookup("0".into()), cwd: "/work".into(), environment: Default::default(), home_policy: TaskHomePolicy::Preserve });
            fake.hold_create(true);
            fake.hold_context(true);
            let factory = EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("timed-recording").unwrap();
            let prepared = factory.admit(TaskAdmissionRequest { source_install: None, topology: None, spec: &spec, label: &label, task_id: "timed-recording", execution: Some(&execution), role: TaskRole::Verifier }).unwrap();
            let clock: Rc<dyn Clock> = sim.clone();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let mut open = factory.open_task(&prepared, EnvironmentOpenContext { reaper: &reaper, clock: &clock, label: &label, agent_deadline: None }, OpenTaskBudget::ReadyV2 { admission_wait: Deadline::from_timeout(clock.clone(), Duration::from_secs(10)), provision_timeout: Duration::from_secs(20) });
            tokio::select! {
                _ = &mut open => panic!("held create returned"),
                _ = async { while fake.creates() == 0 { tokio::task::yield_now().await; } } => {},
            }
            sim.advance_to(9_000_000_000);
            fake.hold_create(false);
            tokio::select! {
                _ = &mut open => panic!("timely admission was lost or held context returned"),
                _ = async { while fake.contexts() == 0 { tokio::task::yield_now().await; } } => {},
            }
            assert!(jumped.get());
            assert_eq!(sim.now_ns(), 12_000_000_000);
            sim.advance_to(finish_ns);
            fake.hold_context(false);
            let result = open.await;
            if finish_ns == 28_000_000_000 {
                result.unwrap().guard.close().await.unwrap();
            } else {
                assert!(matches!(result, Err(TaskRuntimeError::ProvisionExpired)));
            }
            reaper.drain().await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.contexts(), 1);
            assert_eq!(fake.attachments(), usize::from(finish_ns == 28_000_000_000));
            assert_eq!(fake.deletes(), 1);
            assert_eq!(reaper.leaked_environments(), 0);
            assert_eq!(recorder.snapshot().unwrap().history.unresolved_resources().count(), 0);
        }
    }).await;
}

#[tokio::test]
async fn expired_after_synced_intent_records_never_invoked_without_provider_effects() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Verifier,
            )
            .unwrap();
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let jumped = Rc::new(Cell::new(false));
            recorder
                .set_after_append_hook({
                    let sim = sim.clone();
                    let jumped = jumped.clone();
                    move |event| {
                        if matches!(event, Event::CreateIntent { .. }) {
                            jumped.set(true);
                            sim.advance_to(2_000_000_000);
                        }
                    }
                })
                .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("expired-intent").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "expired-intent",
                    execution: Some(&execution),
                    role: TaskRole::Verifier,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = sim;
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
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
                )
                .await;
            assert!(opened.is_err());
            reaper.drain().await;
            assert!(jumped.get());
            assert_eq!(fake.creates(), 0);
            assert_eq!(fake.contexts(), 0);
            assert_eq!(fake.attachments(), 0);
            assert_eq!(fake.deletes(), 0);
            let snapshot = recorder.snapshot().unwrap();
            assert_eq!(snapshot.prefix.records, 3);
            assert_eq!(snapshot.history.unresolved_resources().count(), 0);
            let events: Vec<Event> =
                std::fs::read_to_string(root.path().join("task-custody.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                    .collect();
            assert!(matches!(
                events.last(),
                Some(Event::CreateNotStarted { ordinal: 0, .. })
            ));
        })
        .await;
}

#[tokio::test]
async fn canceled_recorded_create_retains_original_owner_until_exact_release() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Verifier,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.hold_create(true);
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("pending-open").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "pending-agent",
                    execution: Some(&execution),
                    role: TaskRole::Verifier,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let mut open = factory.open_task(
                &prepared,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &clock,
                    label: &label,
                    agent_deadline: None,
                },
                OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                    clock.clone(),
                    Duration::from_secs(5),
                )),
            );
            tokio::select! {
                _ = &mut open => panic!("held create returned"),
                _ = async { while fake.creates() == 0 { tokio::task::yield_now().await; } } => {},
            }
            assert_eq!(recorder.snapshot().unwrap().prefix.records, 2);
            drop(open);
            let mut drain = Box::pin(reaper.drain());
            tokio::select! {
                _ = &mut drain => panic!("in-flight create lost its owner"),
                _ = tokio::task::yield_now() => {},
            }
            fake.hold_create(false);
            drain.await;
            assert_eq!(fake.creates(), 1);
            assert_eq!(fake.deletes(), 1);
            assert_eq!(fake.deleted_targets()[0].generation, "fake-generation-1");
            assert_eq!(fake.contexts(), 0);
            assert_eq!(fake.attachments(), 0);
            assert_eq!(reaper.leaked_environments(), 0);
            let snapshot = recorder.snapshot().unwrap();
            assert_eq!(snapshot.prefix.records, 5);
            assert_eq!(snapshot.history.unresolved_resources().count(), 0);
        })
        .await;
}

#[tokio::test]
async fn durable_edges_precede_effects_and_append_failures_preserve_compensation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for fault in [
                Fault::None,
                Fault::IntentAppend,
                Fault::ObservationAppend,
                Fault::DeleteIntentAppend,
                Fault::ReleaseAppend,
            ] {
                let root = tempfile::tempdir().unwrap();
                let directory = File::open(root.path()).unwrap();
                let execution = TrialExecutionContext {
                    profile: "model".into(),
                    task: "task".into(),
                    repetition_index: 0,
                    trial: 0,
                    generation: 1,
                };
                let recorder = TaskResourceCustodyRecorder::create_new(
                    &directory,
                    execution.clone(),
                    TaskRole::Verifier,
                )
                .unwrap();
                let mechanism = Rc::new(RecordingMechanism {
                    qualification: Qualification::default(),
                    fake: FakeMechanism::new(),
                    root: root.path().to_owned(),
                    fault,
                    refusals: RefCell::new(VecDeque::new()),
                    creates: Cell::new(0),
                    deletes: Cell::new(0),
                    retirements: Cell::new(0),
                });
                let factory =
                    EvalTaskFactory::new(mechanism.clone()).with_resource_custody(recorder.clone());
                let spec = loose_spec();
                let label = EnvLabel::new("recorded-task").unwrap();
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &spec,
                        label: &label,
                        task_id: "recorded-task",
                        execution: Some(&execution),
                        role: TaskRole::Verifier,
                    })
                    .unwrap();
                let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
                if fault == Fault::IntentAppend {
                    mechanism.break_journal();
                }
                let opened = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                            clock.clone(),
                            Duration::from_secs(5),
                        )),
                    )
                    .await;
                if matches!(fault, Fault::IntentAppend | Fault::ObservationAppend) {
                    assert!(opened.is_err());
                } else {
                    let opened = opened.unwrap();
                    if fault == Fault::DeleteIntentAppend {
                        mechanism.break_journal();
                    }
                    assert_eq!(opened.guard.close().await.is_ok(), fault == Fault::None);
                }
                reaper.drain().await;
                assert_eq!(
                    mechanism.retirements.get(),
                    usize::from(fault == Fault::None)
                );
                let expected_effects = usize::from(fault != Fault::IntentAppend);
                assert_eq!(mechanism.creates.get(), expected_effects);
                assert_eq!(mechanism.deletes.get(), expected_effects);
                assert_eq!(mechanism.fake.deletes(), expected_effects);
                assert_eq!(
                    mechanism.fake.attachments(),
                    usize::from(!matches!(
                        fault,
                        Fault::IntentAppend | Fault::ObservationAppend
                    ))
                );
                assert_eq!(
                    mechanism.fake.contexts(),
                    usize::from(!matches!(
                        fault,
                        Fault::IntentAppend | Fault::ObservationAppend
                    ))
                );
                for target in mechanism.fake.deleted_targets() {
                    assert_eq!(target.task_id, prepared.identity.task_id);
                    assert_eq!(target.generation, "fake-generation-1");
                }
                if fault == Fault::None {
                    let events = mechanism.trace();
                    assert!(matches!(
                        events.as_slice(),
                        [
                            Event::Binding { .. },
                            Event::CreateIntent { ordinal: 0, .. },
                            Event::Observed { ordinal: 0, .. },
                            Event::DeleteRequested { ordinal: 0, .. },
                            Event::Released { ordinal: 0, .. }
                        ]
                    ));
                    assert_eq!(
                        recorder
                            .snapshot()
                            .unwrap()
                            .history
                            .unresolved_resources()
                            .count(),
                        0
                    );
                } else {
                    assert!(recorder.is_faulted());
                    assert!(recorder.snapshot().is_err());
                    let retained =
                        std::fs::read_to_string(root.path().join("held-custody.jsonl")).unwrap();
                    let events: Vec<Event> = retained
                        .lines()
                        .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                        .collect();
                    assert!(
                        !events
                            .iter()
                            .any(|event| matches!(event, Event::Released { .. }))
                    );
                    let expected_records = match fault {
                        Fault::IntentAppend => 1,
                        Fault::ObservationAppend => 2,
                        Fault::DeleteIntentAppend => 3,
                        Fault::ReleaseAppend => 4,
                        _ => unreachable!(),
                    };
                    assert_eq!(events.len(), expected_records);
                }
            }
        })
        .await;
}

#[tokio::test]
async fn running_predecessor_stays_in_custody_and_is_deleted_by_id_at_close() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("recreate-custody-running").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "recreate-custody-running-agent",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            // A renamed-away, still-running predecessor is followed but never
            // absent: it stays in cleanup custody and is deleted by ID at
            // close, before the current generation's release.
            fake.recreate_unretired();
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            opened.task.quiesce_agent(&limit).await.unwrap();
            let OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            guard.close().await.unwrap();
            reaper.drain().await;
            let deleted = fake.deleted_targets();
            assert_eq!(deleted.len(), 2, "{deleted:?}");
            assert_eq!(deleted[0].generation, "fake-generation-1");
            assert_eq!(deleted[1].generation, "fake-recreation-1");
            drop(task);
            drop(windows);
            drop(factory);
            drop(recorder);
            let events: Vec<Event> =
                std::fs::read_to_string(root.path().join("task-custody.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                    .collect();
            let released: Vec<&Event> = events
                .iter()
                .filter(|event| matches!(event, Event::Released { .. }))
                .collect();
            assert_eq!(released.len(), 2, "{events:?}");
            let replay =
                TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Agent)
                    .unwrap();
            assert_eq!(replay.history.unresolved_resources().count(), 0);
        })
        .await;
}

#[tokio::test]
async fn a_predecessor_release_fault_still_deletes_the_current_generation() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("recreate-release-fault").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "recreate-release-fault-agent",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            fake.recreate_stopped();
            // Adopt the recreate so the predecessor is carried in custody.
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            opened.task.quiesce_agent(&limit).await.unwrap();
            // The predecessor's release-record append breaks the journal for
            // the current generation's release: the current generation's
            // deletion must still run.
            let journal = root.path().join("task-custody.jsonl");
            let held = root.path().join("held-custody.jsonl");
            recorder
                .set_after_append_hook(move |event| {
                    if matches!(event, Event::Released { .. }) {
                        let _ = std::fs::rename(&journal, &held);
                    }
                })
                .unwrap();
            let OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            assert!(guard.close().await.is_err());
            reaper.drain().await;
            let deleted = fake.deleted_targets();
            assert_eq!(deleted.len(), 2, "{deleted:?}");
            assert_eq!(deleted[1].generation, "fake-recreation-1");
            drop(task);
            drop(windows);
            drop(factory);
        })
        .await;
}

#[tokio::test]
async fn non_absent_predecessor_stays_in_custody_and_is_deleted_by_id_at_close() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("recreate-custody").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "recreate-custody-agent",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            // The predecessor is stopped (lineage dead) but still exists: it
            // must stay in cleanup custody and be deleted by ID at close.
            fake.recreate_stopped();
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            opened.task.quiesce_agent(&limit).await.unwrap();
            let OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            guard.close().await.unwrap();
            reaper.drain().await;
            // Both generations were deleted at close: the predecessor by ID,
            // then the current generation.
            let deleted = fake.deleted_targets();
            assert_eq!(deleted.len(), 2, "{deleted:?}");
            assert_eq!(deleted[0].generation, "fake-generation-1");
            assert_eq!(deleted[1].generation, "fake-recreation-1");
            drop(task);
            drop(windows);
            drop(factory);
            drop(recorder);
            let events: Vec<Event> =
                std::fs::read_to_string(root.path().join("task-custody.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                    .collect();
            let released: Vec<&Event> = events
                .iter()
                .filter(|event| matches!(event, Event::Released { .. }))
                .collect();
            assert_eq!(released.len(), 2, "{events:?}");
            let replay =
                TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Agent)
                    .unwrap();
            assert_eq!(replay.history.unresolved_resources().count(), 0);
        })
        .await;
}

#[tokio::test]
async fn followed_recreate_is_journaled_with_both_generations_and_replays() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("recreate-recording").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "recreate-agent",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            fake.recreate();
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            opened.task.quiesce_agent(&limit).await.unwrap();
            let OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            guard.close().await.unwrap();
            reaper.drain().await;
            drop(task);
            drop(windows);
            drop(factory);
            drop(recorder);
            let events: Vec<Event> =
                std::fs::read_to_string(root.path().join("task-custody.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                    .collect();
            let recreated: Vec<&Event> = events
                .iter()
                .filter(|event| matches!(event, Event::Recreated { .. }))
                .collect();
            assert_eq!(recreated.len(), 1, "{events:?}");
            let Event::Recreated { transition, .. } = recreated[0] else {
                unreachable!()
            };
            assert_eq!(transition.previous_identity.generation, "fake-generation-1");
            assert_eq!(transition.identity.generation, "fake-recreation-1");
            let replay =
                TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Agent)
                    .unwrap();
            assert_eq!(replay.history.unresolved_resources().count(), 0);
        })
        .await;
}

#[tokio::test]
async fn transfer_path_restart_observation_is_journaled_like_the_command_gate() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("restart-transfer-recording").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "restart-transfer-agent",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            // The restart lands at the staging transfer's own identity check
            // (the inspection after the command gate's): the transfer path
            // must journal the transition through the same custody recording
            // instead of consuming the evidence silently.
            let inspections = fake.inspections();
            fake.restart_at_inspection(inspections + 2);
            let install = crate::model::wire::task::protocol::InstallRequest {
                replace_directories: Vec::new(),
                root: "/work".into(),
                uid: 0,
                gid: 0,
                members: Vec::new(),
            };
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start_staged(
                    command,
                    install,
                    Box::new(std::io::Cursor::new(Vec::new())),
                    &limit,
                )
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            opened.task.quiesce_agent(&limit).await.unwrap();
            let OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            guard.close().await.unwrap();
            reaper.drain().await;
            drop(task);
            drop(windows);
            drop(factory);
            drop(recorder);
            let events: Vec<Event> =
                std::fs::read_to_string(root.path().join("task-custody.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                    .collect();
            let restarted: Vec<&Event> = events
                .iter()
                .filter(|event| matches!(event, Event::Restarted { .. }))
                .collect();
            assert_eq!(restarted.len(), 1, "{events:?}");
            let replay =
                TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Agent)
                    .unwrap();
            assert_eq!(replay.history.unresolved_resources().count(), 0);
        })
        .await;
}

#[tokio::test]
async fn followed_restart_records_transition_evidence_before_the_next_command() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            let directory = File::open(root.path()).unwrap();
            let execution = TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            };
            let recorder = TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Agent,
            )
            .unwrap();
            let fake = Rc::new(FakeMechanism::new());
            fake.set_command_context_base(TaskContextRequest {
                user: TaskUserResolution::Lookup("root".into()),
                cwd: "/work".into(),
                environment: Default::default(),
                home_policy: TaskHomePolicy::Preserve,
            });
            let factory =
                EvalTaskFactory::new(fake.clone()).with_resource_custody(recorder.clone());
            let spec = loose_spec();
            let label = EnvLabel::new("restart-recording").unwrap();
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "restart-agent",
                    execution: Some(&execution),
                    role: TaskRole::Agent,
                })
                .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
            let opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    )),
                )
                .await
                .unwrap();
            opened.task.activate_agent(None).unwrap();
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            // A same-generation restart is followed: the next command's
            // identity gate commits the transition evidence, then runs.
            fake.restart();
            let command = opened
                .task
                .command(
                    crate::model::wire::task::protocol::CommandPurpose::Agent,
                    vec!["true".into()],
                )
                .unwrap();
            opened
                .task
                .start(command, &limit)
                .await
                .unwrap()
                .observe(Duration::from_secs(1))
                .await
                .unwrap();
            opened.task.quiesce_agent(&limit).await.unwrap();
            let OpenedTask {
                guard,
                task,
                admission: _,
                windows,
            } = opened;
            guard.close().await.unwrap();
            reaper.drain().await;
            // Retained readback requires the original writer released.
            drop(task);
            drop(windows);
            drop(factory);
            drop(recorder);
            let events: Vec<Event> =
                std::fs::read_to_string(root.path().join("task-custody.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str::<RecordedEvent>(line).unwrap().event)
                    .collect();
            let restarted: Vec<&Event> = events
                .iter()
                .filter(|event| matches!(event, Event::Restarted { .. }))
                .collect();
            assert_eq!(restarted.len(), 1, "{events:?}");
            let Event::Restarted {
                identity,
                previous_started_at,
                observed_started_at,
                previous_restart_count,
                observed_restart_count,
                ..
            } = restarted[0]
            else {
                unreachable!()
            };
            assert_eq!(identity.generation, "fake-generation-1");
            assert_eq!(previous_started_at, "fake-start-0");
            assert_eq!(observed_started_at, "fake-start-1");
            assert_eq!((*previous_restart_count, *observed_restart_count), (0, 1));
            let replay =
                TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Agent)
                    .unwrap();
            assert_eq!(replay.history.unresolved_resources().count(), 0);
        })
        .await;
}
