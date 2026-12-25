// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original terminal retirement, live unresolved pins and actual descriptor bounds.

use crate::docker_integration::mechanism_fixture::spec;
use crate::execution::task_runtime::{
    HelperTransport, LocalBoxFuture, PreparedTaskOpen, TaskPreparationRetirement,
};
use crate::execution::{
    Deadline,
    task_custody::recording::{
        TaskResourceAdmissionScope, TaskResourceCustodyRecorder, TaskResourceCustodyRecovery,
    },
    task_runtime::{EvalTaskFactory, OpenTaskBudget, TaskAdmissionRequest, TaskMechanism},
};
use crate::model::wire::task::runtime::{
    DeletionObservation, TaskRole, TaskRuntimeError, TrialExecutionContext,
};
use crate::model::wire::task::runtime::{
    HelperMode, OwnedTaskIdentity, TargetObservation, TaskPathProtections,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::timeout;
use aiperf_core::fsio::artifact_file;
use aiperf_eval::docker::{
    command_authority_available,
    task_fixture::{write_fixture_cli, write_record_template},
    task_mechanism::{DockerTaskMechanism, probe::bound_preparation},
};
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
};
use std::{any::Any, cell::RefCell, rc::Weak};
use std::{fs::File, path::PathBuf, rc::Rc, time::Duration};
use tokio::sync::oneshot;

struct QualifyOnly {
    inner: Rc<DockerTaskMechanism>,
    pause: RefCell<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
}

impl TaskMechanism for QualifyOnly {
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        self.inner.admit(request)
    }
    fn qualify_preparation<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        scope: Option<&'a TaskResourceAdmissionScope>,
    ) -> LocalBoxFuture<'a, Result<PreparedTaskOpen, TaskRuntimeError>> {
        Box::pin(async move {
            let qualified = self.inner.qualify_preparation(open, scope).await?;
            let (reached, release) = self.pause.borrow_mut().take().unwrap();
            reached.send(()).unwrap();
            release.await.map_err(|_| TaskRuntimeError::Closed)?;
            Ok(qualified)
        })
    }
    fn retire_preparation(
        &self,
        retirement: TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        self.inner.retire_preparation(retirement)
    }
    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        self.inner.path_protections(target)
    }
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.create(open)
    }
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.inspect(target)
    }
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.inner.open_helper_stream(target, mode)
    }
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        self.inner.delete(target)
    }
}

struct RetirementFixture {
    root: tempfile::TempDir,
    fixture: PathBuf,
    mechanism: Rc<DockerTaskMechanism>,
    clock: Rc<SimClock>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// Only the linux-gated retirement control constructs these two rows; the
    /// other platforms still match on them, so they are referenced but never
    /// built there.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Completed,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    QualifiedOnly,
    BoundAccountingFault,
    Unresolved,
    /// The create client stalls past the open deadline and is dropped mid-call;
    /// the daemon never materializes the container.
    AbandonedCreate,
}

struct Observation {
    directory: File,
    execution: TrialExecutionContext,
    provider: Weak<dyn Any>,
}

impl RetirementFixture {
    fn new() -> Option<Self> {
        if !command_authority_available() {
            return None;
        }
        let root = tempfile::tempdir().unwrap();
        let fixture = root.path().join("fixture");
        std::fs::create_dir(&fixture).unwrap();
        let cli = write_fixture_cli(&fixture);
        let clock = Rc::new(SimClock::new());
        let mut mechanism =
            DockerTaskMechanism::with_cli_for_test(&cli.to_string_lossy(), clock.clone()).unwrap();
        let selection = mechanism.selection_for_probe().with_values(&[]);
        mechanism.replace_selection_for_probe(selection);
        Some(Self {
            root,
            fixture,
            mechanism: Rc::new(mechanism),
            clock,
        })
    }

    async fn row(&self, index: usize, row: Row) -> Observation {
        let watchdog: Rc<dyn Clock> = RealClock::new();
        timeout(&watchdog, 10_000_000_000, self.row_inner(index, row))
            .await
            .unwrap_or_else(|_| panic!("preparation retirement row {index} watchdog expired"))
    }

    async fn row_inner(&self, index: usize, row: Row) -> Observation {
        let task_id = format!("retirement-{index}");
        let parent = File::open(self.root.path()).unwrap();
        let directory =
            artifact_file::create_private_directory_at(&parent, &format!("role-{index}")).unwrap();
        let execution = TrialExecutionContext {
            profile: "model".into(),
            task: task_id.clone(),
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
        let (resume, release) = oneshot::channel();
        let mechanism: Rc<dyn TaskMechanism> =
            if matches!(row, Row::QualifiedOnly | Row::BoundAccountingFault) {
                Rc::new(QualifyOnly {
                    inner: self.mechanism.clone(),
                    pause: RefCell::new(Some((reached, release))),
                })
            } else {
                self.mechanism.clone()
            };
        let factory = EvalTaskFactory::new(mechanism).with_resource_custody(recorder.clone());
        let mut spec = spec("sha256:proof");
        // Actual echoed Resolve is a protocol refusal. Only original cleanup
        // and accounting, never a fabricated CLI/runtime outcome, retire this row.
        spec.user = Some("0:0".into());
        let label = EnvLabel::new("runlab1").unwrap();
        let prepared = factory
            .admit(TaskAdmissionRequest {
                topology: None,
                source_install: None,
                spec: &spec,
                label: &label,
                task_id: &task_id,
                execution: Some(&execution),
                role: TaskRole::Verifier,
            })
            .unwrap();
        let provider = Rc::downgrade(&prepared.provider);
        write_record_template(
            &self.fixture,
            &format!("aiperf-task-runlab1-{task_id}"),
            &format!("{:064x}", index + 1),
            "sha256:proof",
            &task_id,
        );
        let marker = self.fixture.join("rm-started");
        if marker.exists() {
            std::fs::remove_file(&marker).unwrap();
        }
        if row == Row::Unresolved {
            std::fs::write(self.fixture.join("rm-error"), "").unwrap();
        }
        if row == Row::AbandonedCreate {
            std::fs::write(self.fixture.join("stall-create"), "").unwrap();
        }
        let clock: Rc<dyn Clock> = self.clock.clone();
        let reaper = EnvironmentReaper::new(clock.clone(), 4, 1_000_000_000);
        let mut pending = factory.open_task(
            &prepared,
            EnvironmentOpenContext {
                reaper: &reaper,
                clock: &clock,
                label: &label,
                agent_deadline: None,
            },
            OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                clock.clone(),
                Duration::from_secs(30),
            )),
        );
        match row {
            Row::QualifiedOnly => {
                observed.await.unwrap();
                assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
                assert!(
                    self.mechanism
                        .preparation_entry_for_probe(&task_id)
                        .unwrap()
                        .has_unresolved,
                    "genuine private binding retains preparation before any intent"
                );
                assert!(
                    !marker.exists(),
                    "qualification never invoked create or delete"
                );
                drop(pending);
                reaper.drain().await;
                assert!(
                    resume.send(()).is_err(),
                    "terminal original actor cannot resume create"
                );
                assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
            }
            Row::BoundAccountingFault => {
                observed.await.unwrap();
                assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
                let journal = self
                    .root
                    .path()
                    .join(format!("role-{index}/task-custody.jsonl"));
                let held = journal.with_file_name("held-task-custody.jsonl");
                let before = std::fs::read(&journal).unwrap();
                // Fault the original begin-create append after genuine private
                // binding, before the original actor can invoke any create.
                std::fs::rename(&journal, &held).unwrap();
                resume.send(()).unwrap();
                assert_eq!(pending.await.err(), Some(TaskRuntimeError::Uncertain));
                reaper.drain().await;
                assert!(recorder.snapshot().is_err());
                assert_eq!(std::fs::read(&held).unwrap(), before);
                assert!(!marker.exists());
                assert!(!self.fixture.join("alive").exists());
                assert!(
                    matches!(std::fs::symlink_metadata(self.fixture.join("counter")), Err(error) if error.kind() == std::io::ErrorKind::NotFound),
                    "no physical resource command was invoked"
                );
                // Restore only the SAME named journal entry to isolate actual
                // lock contention below. Original accounting stays sticky-faulted;
                // this creates no event, ordinal, completion or retirement witness.
                std::fs::rename(&held, &journal).unwrap();
                assert!(recorder.snapshot().is_err());
            }
            Row::Completed => {
                assert!(
                    pending.await.is_err(),
                    "the actual echo fixture refuses Resolve"
                );
                reaper.drain().await;
                assert!(marker.exists());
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
            Row::AbandonedCreate => {
                while aiperf_eval::docker::task_fixture::read_call(&self.fixture, 0).is_empty() {
                    tokio::select! {
                        biased;
                        result = &mut pending => panic!("a stalled create settled before its deadline: {:?}", result.err()),
                        () = tokio::task::yield_now() => {}
                    }
                }
                assert_eq!(
                    aiperf_eval::docker::task_fixture::read_call(&self.fixture, 0)[0],
                    "create"
                );
                // Reach the open deadline, then keep the virtual clock moving one
                // second at a time so every bounded cleanup wait can expire.
                self.clock.advance_to(self.clock.now_ns() + 30_000_000_000);
                let outcome = loop {
                    tokio::select! {
                        biased;
                        result = &mut pending => break result,
                        () = tokio::task::yield_now() => {
                            self.clock.advance_to(self.clock.now_ns() + 1_000_000_000);
                        }
                    }
                };
                drop(pending);
                assert_eq!(outcome.err(), Some(TaskRuntimeError::Uncertain));
                let mut drain = std::pin::pin!(reaper.drain());
                loop {
                    tokio::select! {
                        biased;
                        () = &mut drain => break,
                        () = tokio::task::yield_now() => {
                            self.clock.advance_to(self.clock.now_ns() + 1_000_000_000);
                        }
                    }
                }
                assert!(
                    !marker.exists(),
                    "no exact container ID ever existed to remove"
                );
                assert_eq!(
                    recorder
                        .snapshot()
                        .unwrap()
                        .history
                        .unresolved_resources()
                        .count(),
                    1,
                    "an absent inspect must not record the abandoned create as released"
                );
            }
            Row::Unresolved => {
                while !marker.exists() {
                    tokio::select! {
                        biased;
                        result = &mut pending => panic!("original unresolved open settled before delete: {:?}", result.err()),
                        () = tokio::task::yield_now() => {}
                    }
                }
                self.clock.advance_to(self.clock.now_ns() + 1_000_000_000);
                assert_eq!(pending.await.err(), Some(TaskRuntimeError::Uncertain));
                reaper.drain().await;
                assert_eq!(
                    recorder
                        .snapshot()
                        .unwrap()
                        .history
                        .unresolved_resources()
                        .count(),
                    1
                );
            }
        }
        assert_eq!(
            reaper.leaked_environments(),
            u64::from(matches!(row, Row::Unresolved | Row::AbandonedCreate))
        );
        drop(prepared);
        drop(factory);
        drop(recorder);
        drop(reaper);
        let entry = self
            .mechanism
            .preparation_entry_for_probe(&task_id)
            .unwrap();
        let is_retained = matches!(
            row,
            Row::Unresolved | Row::BoundAccountingFault | Row::AbandonedCreate
        );
        assert_eq!(entry.has_unresolved, is_retained);
        assert_eq!(provider.upgrade().is_some(), is_retained);
        if !is_retained {
            assert!(
                !entry.has_preparation,
                "completed entry retains only never-reuse tombstone"
            );
            assert!(matches!(
                self.mechanism.admit(TaskAdmissionRequest {
                    topology: None,
                    source_install: None,
                    spec: &spec,
                    label: &label,
                    task_id: &task_id,
                    execution: Some(&execution),
                    role: TaskRole::Verifier,
                }),
                Err(TaskRuntimeError::Admission)
            ));
            let mut recovery = TaskResourceCustodyRecovery::open_existing(
                &directory,
                &execution,
                TaskRole::Verifier,
            )
            .unwrap();
            assert_eq!(
                recovery
                    .snapshot()
                    .unwrap()
                    .history
                    .unresolved_resources()
                    .count(),
                0
            );
        } else {
            assert_eq!(self.fixture.join("alive").exists(), row == Row::Unresolved);
            if row == Row::BoundAccountingFault {
                let bound = provider.upgrade().unwrap();
                let bound = bound_preparation(bound.as_ref()).unwrap();
                assert!(
                    bound.ownership.unwrap().is_err(),
                    "the original bound scope still owns its sticky accounting fault"
                );
                assert!(
                    bound.material_root.unwrap().is_dir(),
                    "original material survives caller and actor teardown"
                );
            }
            assert!(
                TaskResourceCustodyRecovery::open_existing(
                    &directory,
                    &execution,
                    TaskRole::Verifier
                )
                .is_err(),
                "unresolved original ownership retains the real journal lock"
            );
        }
        Observation {
            directory,
            execution,
            provider,
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn repeated_journaled_tasks_retire_descriptors_and_original_locks() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(repeated_journaled_tasks_retire_descriptors_and_original_locks)
        ),
        &[],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(tokio::task::LocalSet::new().run_until(async {
        let Some(fixture) = RetirementFixture::new() else { return; };
        let mut baseline = None;
        for index in 0..16 {
            let row = if index % 2 == 0 { Row::Completed } else { Row::QualifiedOnly };
            drop(fixture.row(index, row).await);
            let descriptors = std::fs::read_dir("/proc/self/fd").unwrap().count();
            if let Some(baseline) = baseline {
                assert!(descriptors <= baseline + 2, "completed/qualified-only rows must not accumulate descriptors: baseline={baseline} current={descriptors}");
            } else {
                baseline = Some(descriptors);
            }
        }
        assert_eq!(fixture.mechanism.preparation_count_for_probe(), 16);
    }));
}

#[tokio::test(flavor = "current_thread")]
async fn bound_preparation_survives_precreate_accounting_fault_without_physical_leak() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let Some(fixture) = RetirementFixture::new() else {
                return;
            };
            let observation = fixture.row(0, Row::BoundAccountingFault).await;
            assert!(observation.provider.upgrade().is_some());
            let RetirementFixture {
                root: _root,
                mechanism,
                ..
            } = fixture;
            drop(mechanism);
            assert!(observation.provider.upgrade().is_none());
            let mut recovery = TaskResourceCustodyRecovery::open_existing(
                &observation.directory,
                &observation.execution,
                TaskRole::Verifier,
            )
            .unwrap();
            let original = recovery.snapshot().unwrap();
            assert_eq!(
                original.prefix.records, 1,
                "no synthetic create or not-started event"
            );
            assert_eq!(original.history.unresolved_resources().count(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unresolved_original_preparation_keeps_material_and_scope_until_worker_release() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let Some(fixture) = RetirementFixture::new() else {
                return;
            };
            let observation = fixture.row(0, Row::Unresolved).await;
            assert!(observation.provider.upgrade().is_some());
            let RetirementFixture {
                root: _root,
                mechanism,
                ..
            } = fixture;
            drop(mechanism);
            assert!(observation.provider.upgrade().is_none());
            let mut recovery = TaskResourceCustodyRecovery::open_existing(
                &observation.directory,
                &observation.execution,
                TaskRole::Verifier,
            )
            .unwrap();
            assert_eq!(
                recovery
                    .snapshot()
                    .unwrap()
                    .history
                    .unresolved_resources()
                    .count(),
                1
            );
        })
        .await;
}

/// A create abandoned at its deadline keeps unresolved custody: the open is
/// uncertain, the journal records no release, and the preparation stays
/// retained, unlike every settled row. This composes the real mechanism with the
/// factory, reaper and recorder end to end; the mechanism-level proof that an
/// unsettled create is not released on an absent inspect lives in `task_mechanism::abandoned_create_with_an_absent_inspect_*`, because
/// the open's own deadline also yields these observables.
#[tokio::test(flavor = "current_thread")]
async fn abandoned_create_keeps_unresolved_custody_and_records_no_release() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let Some(fixture) = RetirementFixture::new() else {
                return;
            };
            let observation = fixture.row(0, Row::AbandonedCreate).await;
            assert!(observation.provider.upgrade().is_some());
            let RetirementFixture {
                root: _root,
                mechanism,
                ..
            } = fixture;
            drop(mechanism);
            assert!(observation.provider.upgrade().is_none());
            let mut recovery = TaskResourceCustodyRecovery::open_existing(
                &observation.directory,
                &observation.execution,
                TaskRole::Verifier,
            )
            .unwrap();
            assert_eq!(
                recovery
                    .snapshot()
                    .unwrap()
                    .history
                    .unresolved_resources()
                    .count(),
                1
            );
        })
        .await;
}
