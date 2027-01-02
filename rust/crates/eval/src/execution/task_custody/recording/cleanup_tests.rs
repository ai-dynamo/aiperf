// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original locked-file reconciliation controls with an explicit fake backend.
//! Positive fake release is not evidence of real Docker or Kubernetes cleanup.

use super::*;

fn fixture() -> (
    tempfile::TempDir,
    File,
    TrialExecutionContext,
    OwnedTaskIdentity,
) {
    let root = tempfile::tempdir().unwrap();
    let directory = File::open(root.path()).unwrap();
    let execution = TrialExecutionContext {
        profile: "model".into(),
        task: "task".into(),
        repetition_index: 0,
        trial: 0,
        generation: 1,
    };
    let mut identity = OwnedTaskIdentity {
        task_id: "original-task".into(),
        backend: "docker-cli".into(),
        site: "original-site".into(),
        resource: "original-resource".into(),
        generation: "original-generation".into(),
        container_generation: None,
        container: "main".into(),
        image: "original-image".into(),
    };
    identity.generation.clear();
    (root, directory, execution, identity)
}

struct FakeCleanup {
    execution: TrialExecutionContext,
    role: TaskRole,
    owned: Vec<OwnedTaskIdentity>,
    resources: RefCell<Vec<OwnedTaskIdentity>>,
    calls: RefCell<Vec<(OwnedTaskIdentity, bool)>>,
    actions: RefCell<std::collections::VecDeque<Action>>,
    after_delete: RefCell<Option<Box<dyn FnOnce()>>>,
}

enum Action {
    Delete,
    Refuse,
    RefuseAfter(Box<dyn FnOnce()>),
    Transport,
    Unresolved,
    Pending,
}

impl FakeCleanup {
    fn new(execution: &TrialExecutionContext, identities: &[OwnedTaskIdentity]) -> Self {
        Self {
            execution: execution.clone(),
            role: TaskRole::Verifier,
            owned: identities.to_vec(),
            resources: RefCell::new(identities.to_vec()),
            calls: RefCell::new(Vec::new()),
            actions: RefCell::new(std::collections::VecDeque::new()),
            after_delete: RefCell::new(None),
        }
    }
}

impl TaskResourceCleanupBackend for FakeCleanup {
    fn delete<'a>(
        &'a self,
        target: TaskResourceCleanupTarget<'a>,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            if target.execution() != &self.execution
                || target.role() != self.role
                || !self.owned.contains(target.identity())
            {
                return Err(TaskRuntimeError::Identity);
            }
            self.calls
                .borrow_mut()
                .push((target.identity().clone(), target.is_current()));
            let action = self
                .actions
                .borrow_mut()
                .pop_front()
                .unwrap_or(Action::Delete);
            match action {
                Action::Refuse => return Err(TaskRuntimeError::Refused),
                Action::RefuseAfter(effect) => {
                    effect();
                    return Err(TaskRuntimeError::Refused);
                }
                Action::Transport => return Err(TaskRuntimeError::Transport),
                Action::Unresolved => return Ok(DeletionObservation { is_absent: false }),
                Action::Pending => return std::future::pending().await,
                Action::Delete => {}
            }
            self.resources
                .borrow_mut()
                .retain(|identity| identity != target.identity());
            let after_delete = self.after_delete.borrow_mut().take();
            if let Some(after_delete) = after_delete {
                after_delete();
            }
            Ok(DeletionObservation {
                is_absent: !self.resources.borrow().contains(target.identity()),
            })
        })
    }
}

fn retained(
    recreate: bool,
) -> (
    tempfile::TempDir,
    File,
    TrialExecutionContext,
    Vec<OwnedTaskIdentity>,
) {
    let (root, directory, execution, mut identity) = fixture();
    let recorder =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .unwrap();
    recorder.register_admission(&identity, false).unwrap();
    let ordinal = recorder.begin_create(&identity, false).unwrap();
    identity.generation = "generation-a".into();
    recorder.observed(ordinal, &identity).unwrap();
    let mut identities = vec![identity.clone()];
    if recreate {
        let mut current = identity.clone();
        current.generation = "generation-b".into();
        recorder
            .recreated(
                ordinal,
                &crate::model::wire::task::runtime::RecreateTransition {
                    previous_identity: identity,
                    previous_image_id: "sha256:old".into(),
                    observed_image_id: "sha256:new".into(),
                    previous_generation_retired: true,
                    previous_generation_absent: false,
                    previous_started_at: "t1".into(),
                    observed_started_at: "t2".into(),
                    previous_restart_count: 0,
                    observed_restart_count: 0,
                },
                &current,
                42,
            )
            .unwrap();
        identities.push(current);
    }
    drop(recorder);
    (root, directory, execution, identities)
}

fn events(root: &std::path::Path) -> Vec<Event> {
    std::fs::read_to_string(root.join("task-custody.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .map(|row| serde_json::from_value(row["event"].clone()).unwrap())
        .collect()
}

fn clock() -> Rc<dyn Clock> {
    Rc::new(aiperf_core::clock::SimClock::new())
}

#[tokio::test(flavor = "current_thread")]
async fn actual_locked_recovery_commits_one_intent_and_predecessor_first_release() {
    let (root, directory, execution, identities) = retained(true);
    let backend = FakeCleanup::new(&execution, &identities);
    let clock = clock();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    assert!(
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .is_err()
    );
    let result = recovery
        .reconcile(&backend, &clock, &deadline)
        .await
        .unwrap();
    assert_eq!(result.history.unresolved_resources().count(), 0);
    assert!(backend.resources.borrow().is_empty());
    assert_eq!(
        *backend.calls.borrow(),
        vec![
            (identities[0].clone(), false),
            (identities[1].clone(), true)
        ]
    );
    let rows = events(root.path());
    assert!(
        matches!(&rows[4], Event::DeleteRequested { ordinal: 0, identity } if identity == &identities[1])
    );
    assert!(
        matches!(&rows[5], Event::Released { ordinal: 0, identity } if identity == &identities[0])
    );
    assert!(
        matches!(&rows[6], Event::Released { ordinal: 0, identity } if identity == &identities[1])
    );
    assert_eq!(result.prefix.records, 7);
    let before = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
    recovery
        .reconcile(&backend, &clock, &deadline)
        .await
        .unwrap();
    assert_eq!(backend.calls.borrow().len(), 2);
    assert_eq!(
        std::fs::read(root.path().join("task-custody.jsonl")).unwrap(),
        before
    );
}

#[tokio::test(flavor = "current_thread")]
async fn interrupted_delete_replays_without_duplicate_intent_or_predecessor_release() {
    let (root, directory, execution, identities) = retained(true);
    let backend = FakeCleanup::new(&execution, &identities);
    backend
        .actions
        .borrow_mut()
        .extend([Action::Delete, Action::Refuse]);
    let clock = clock();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    assert_eq!(
        recovery.reconcile(&backend, &clock, &deadline).await.err(),
        Some(TaskRuntimeError::Refused)
    );
    let partial = recovery.snapshot().unwrap();
    assert_eq!(partial.prefix.records, 6);
    let pending = partial.history.pending_resources().next().unwrap();
    assert_eq!(pending.ordinal(), 0);
    assert!(pending.is_delete_requested());
    assert_eq!(
        pending.generations().collect::<Vec<_>>(),
        vec![&identities[1]]
    );
    drop(recovery);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    recovery
        .reconcile(&backend, &clock, &deadline)
        .await
        .unwrap();
    assert_eq!(
        backend
            .calls
            .borrow()
            .iter()
            .map(|(identity, _)| identity.generation.as_str())
            .collect::<Vec<_>>(),
        vec!["generation-a", "generation-b", "generation-b"]
    );
    let rows = events(root.path());
    assert_eq!(
        rows.iter()
            .filter(|event| matches!(event, Event::DeleteRequested { .. }))
            .count(),
        1
    );
    assert_eq!(
        rows.iter()
            .filter(|event| matches!(event, Event::Released { .. }))
            .count(),
        2
    );
}

#[tokio::test(flavor = "current_thread")]
async fn named_replacement_or_mutation_fences_cleanup_before_backend_effects() {
    for replacement in [false, true] {
        let (root, directory, execution, identities) = retained(false);
        let backend = FakeCleanup::new(&execution, &identities);
        let clock = clock();
        let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
        let mut recovery =
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .unwrap();
        let named = root.path().join("task-custody.jsonl");
        let original = std::fs::read(&named).unwrap();
        if replacement {
            std::fs::rename(&named, root.path().join("original-custody.jsonl")).unwrap();
            std::fs::write(&named, &original).unwrap();
        } else {
            let changed = String::from_utf8(original.clone()).unwrap().replacen(
                "\"profile\":\"model\"",
                "\"profile\":\"other\"",
                1,
            );
            assert_eq!(changed.len(), original.len());
            std::fs::write(&named, changed).unwrap();
        }
        assert_eq!(
            recovery.reconcile(&backend, &clock, &deadline).await.err(),
            Some(TaskRuntimeError::Uncertain)
        );
        assert!(recovery.is_faulted.get());
        assert!(backend.calls.borrow().is_empty());
        assert!(recovery.snapshot().is_err());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn release_publication_fault_never_adopts_uncommitted_cleanup() {
    let (root, directory, execution, identities) = retained(false);
    let backend = FakeCleanup::new(&execution, &identities);
    let named = root.path().join("task-custody.jsonl");
    let moved = root.path().join("retained-custody.jsonl");
    *backend.after_delete.borrow_mut() =
        Some(Box::new(move || std::fs::rename(named, moved).unwrap()));
    let clock = clock();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    assert_eq!(
        recovery.reconcile(&backend, &clock, &deadline).await.err(),
        Some(TaskRuntimeError::Uncertain)
    );
    assert!(
        backend.resources.borrow().is_empty(),
        "actual fake deletion happened, journal release did not"
    );
    assert_eq!(
        recovery
            .state
            .borrow()
            .history
            .unresolved_resources()
            .count(),
        1
    );
    assert!(recovery.is_faulted.get());
    let retained = std::fs::read_to_string(root.path().join("retained-custody.jsonl")).unwrap();
    assert!(retained.contains("delete_requested"));
    assert!(!retained.contains("\"kind\":\"released\""));
}

#[tokio::test(flavor = "current_thread")]
async fn original_expired_deadline_and_foreign_backend_never_release_custody() {
    let (root, directory, execution, identities) = retained(false);
    let mut backend = FakeCleanup::new(&execution, &identities);
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_nanos(10));
    let before = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    sim.advance_to(10);
    assert_eq!(
        recovery.reconcile(&backend, &clock, &deadline).await.err(),
        Some(TaskRuntimeError::Deadline)
    );
    assert!(backend.calls.borrow().is_empty());
    assert_eq!(
        std::fs::read(root.path().join("task-custody.jsonl")).unwrap(),
        before
    );
    backend.execution.generation += 1;
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
    assert_eq!(
        recovery.reconcile(&backend, &clock, &deadline).await.err(),
        Some(TaskRuntimeError::Identity)
    );
    let observed = recovery.snapshot().unwrap();
    assert_eq!(observed.history.unresolved_resources().count(), 1);
    assert!(
        observed
            .history
            .pending_resources()
            .next()
            .unwrap()
            .is_delete_requested()
    );
    assert_eq!(observed.prefix.records, 4);
    assert_eq!(backend.resources.borrow().len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn pending_backend_expires_only_at_original_deadline_and_remains_deleting() {
    let (_root, directory, execution, identities) = retained(false);
    let backend = FakeCleanup::new(&execution, &identities);
    backend.actions.borrow_mut().push_back(Action::Pending);
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_nanos(100));
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    {
        let pending = recovery.reconcile(&backend, &clock, &deadline);
        tokio::pin!(pending);
        tokio::select! {
            _ = &mut pending => panic!("held original delete returned"),
            _ = async { while backend.calls.borrow().is_empty() { tokio::task::yield_now().await; } } => {}
        }
        sim.advance_to(100);
        assert_eq!(pending.await.err(), Some(TaskRuntimeError::Deadline));
    }
    let snapshot = recovery.snapshot().unwrap();
    assert!(
        snapshot
            .history
            .pending_resources()
            .next()
            .unwrap()
            .is_delete_requested()
    );
    assert_eq!(snapshot.prefix.records, 4);
    assert_eq!(backend.resources.borrow().len(), 1);
    assert!(!recovery.is_faulted.get());
}

#[tokio::test(flavor = "current_thread")]
async fn original_transient_and_unresolved_retry_waits_preserve_exact_target() {
    let (_root, directory, execution, identities) = retained(false);
    let backend = FakeCleanup::new(&execution, &identities);
    backend
        .actions
        .borrow_mut()
        .extend([Action::Transport, Action::Unresolved, Action::Delete]);
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let pending = recovery.reconcile(&backend, &clock, &deadline);
    tokio::pin!(pending);
    for (calls, instant) in [(1, 100_000_000), (2, 300_000_000)] {
        tokio::select! {
            _ = &mut pending => panic!("delete returned before actual retry"),
            _ = async { while backend.calls.borrow().len() < calls { tokio::task::yield_now().await; } } => {}
        }
        sim.advance_to(instant);
    }
    let result = pending.await.unwrap();
    assert_eq!(result.history.unresolved_resources().count(), 0);
    assert_eq!(backend.calls.borrow().len(), 3);
    assert!(
        backend
            .calls
            .borrow()
            .iter()
            .all(|(identity, current)| identity == &identities[0] && *current)
    );
    assert_eq!(sim.now_ns(), 300_000_000);
}

#[test]
fn append_rejection_preserves_original_fold_and_sticky_fault() {
    let (root, directory, execution, identities) = retained(false);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let before = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
    std::fs::rename(
        root.path().join("task-custody.jsonl"),
        root.path().join("retained-custody.jsonl"),
    )
    .unwrap();
    let event = Event::DeleteRequested {
        ordinal: 0,
        identity: identities[0].clone(),
    };
    assert_eq!(
        {
            let mut state = recovery.state.borrow_mut();
            let RecoveryState {
                journal, history, ..
            } = &mut *state;
            append_transition(journal, history, &event, &recovery.is_faulted)
        },
        Err(TaskRuntimeError::Uncertain)
    );
    assert!(recovery.is_faulted.get());
    assert!(
        !recovery
            .state
            .borrow()
            .history
            .pending_resources()
            .next()
            .unwrap()
            .is_delete_requested()
    );
    assert_eq!(
        std::fs::read(root.path().join("retained-custody.jsonl")).unwrap(),
        before
    );
    assert!(recovery.snapshot().is_err());
}

struct ScopedCleanup {
    backend: FakeCleanup,
    custody: TaskResourceScopeRetention,
}

impl TaskResourceCleanupBackend for ScopedCleanup {
    fn delete<'a>(
        &'a self,
        target: TaskResourceCleanupTarget<'a>,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            self.custody.revalidate()?;
            assert_eq!(self.custody.execution(), target.execution());
            assert_eq!(self.custody.role(), target.role());
            self.custody.with_directory(|directory| {
                aiperf_core::fsio::artifact_file::open_regular_file_at(
                    directory,
                    "provider-binding",
                )
                .map(|_| ())
                .map_err(|_| TaskRuntimeError::Identity)
            })?;
            let observation = self.backend.delete(target).await?;
            self.custody.revalidate()?;
            Ok(observation)
        })
    }
}

#[test]
fn fresh_scope_retains_original_lock_and_role_directory_before_intent() {
    let (root, directory, execution, _) = fixture();
    let recorder =
        TaskResourceCustodyRecorder::create_new(&directory, execution.clone(), TaskRole::Verifier)
            .unwrap();
    let scope = recorder.admission_scope().unwrap();
    assert_eq!(scope.execution(), &execution);
    assert_eq!(scope.role(), TaskRole::Verifier);
    scope
        .with_directory(|directory| {
            aiperf_core::fsio::artifact_file::write_create_new_at(
                directory,
                "provider-binding",
                b"original provider fixture",
            )
            .map_err(|_| TaskRuntimeError::Uncertain)
        })
        .unwrap();
    assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
    let retained = scope.retain().unwrap();
    drop(scope);
    drop(recorder);
    retained.revalidate().unwrap();
    assert!(
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .is_err()
    );
    assert_eq!(
        std::fs::read(root.path().join("provider-binding")).unwrap(),
        b"original provider fixture"
    );
    drop(retained);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    assert_eq!(recovery.snapshot().unwrap().prefix.records, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn owned_scope_uses_same_current_journal_during_mutable_reconciliation() {
    let (root, directory, execution, identities) = retained(true);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let scope = recovery.recovery_scope().unwrap();
    assert_eq!(scope.execution(), &execution);
    assert_eq!(scope.role(), TaskRole::Verifier);
    scope
        .with_directory(|directory| {
            aiperf_core::fsio::artifact_file::write_create_new_at(
                directory,
                "provider-binding",
                b"original provider fixture",
            )
            .map_err(|_| TaskRuntimeError::Uncertain)
        })
        .unwrap();
    let backend = ScopedCleanup {
        backend: FakeCleanup::new(&execution, &identities),
        custody: scope.retain().unwrap(),
    };
    drop(scope);
    let clock = clock();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
    let result = recovery
        .reconcile(&backend, &clock, &deadline)
        .await
        .unwrap();
    assert_eq!(result.prefix.records, 7);
    backend.custody.revalidate().unwrap();
    assert!(backend.backend.resources.borrow().is_empty());
    drop(recovery);
    assert!(
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .is_err()
    );
    drop(backend);
    let replay =
        TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    assert_eq!(replay.prefix, result.prefix);
    assert_eq!(events(root.path()).len(), 7);
}

#[test]
fn scoped_binding_postcheck_faults_the_actual_original_owner() {
    let (root, directory, execution, _) = retained(false);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let scope = recovery.recovery_scope().unwrap();
    let retained = scope.retain().unwrap();
    let named = root.path().join("task-custody.jsonl");
    let moved = root.path().join("original-custody.jsonl");
    let original = std::fs::read(&named).unwrap();
    assert_eq!(
        retained.with_directory(|_| {
            std::fs::rename(&named, &moved).unwrap();
            Ok(())
        }),
        Err(TaskRuntimeError::Uncertain)
    );
    assert!(retained.revalidate().is_err());
    assert!(scope.revalidate().is_err());
    assert!(recovery.snapshot().is_err());
    assert!(recovery.is_faulted.get());
    assert_eq!(std::fs::read(moved).unwrap(), original);
}

#[test]
fn scoped_operation_error_does_not_skip_postcheck_or_invent_a_journal_fault() {
    let (_root, directory, execution, _) = retained(false);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let scope = recovery.recovery_scope().unwrap();
    let retained = scope.retain().unwrap();
    assert_eq!(
        retained.with_directory::<()>(|_| Err(TaskRuntimeError::Refused)),
        Err(TaskRuntimeError::Refused)
    );
    retained.revalidate().unwrap();
    assert!(!recovery.is_faulted.get());
    assert_eq!(recovery.snapshot().unwrap().prefix.records, 3);
}

#[tokio::test(flavor = "current_thread")]
async fn refused_backend_still_rechecks_original_prefix_and_sticky_fault() {
    let (root, directory, execution, identities) = retained(false);
    let backend = FakeCleanup::new(&execution, &identities);
    let named = root.path().join("task-custody.jsonl");
    let moved = root.path().join("retained-custody.jsonl");
    backend
        .actions
        .borrow_mut()
        .push_back(Action::RefuseAfter(Box::new(move || {
            std::fs::rename(named, moved).unwrap();
        })));
    let clock = clock();
    let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    assert_eq!(
        recovery.reconcile(&backend, &clock, &deadline).await.err(),
        Some(TaskRuntimeError::Uncertain)
    );
    assert!(recovery.is_faulted.get());
    assert_eq!(backend.resources.borrow().len(), 1);
    assert_eq!(backend.calls.borrow().len(), 1);
    assert!(recovery.snapshot().is_err());
    let original = std::fs::read_to_string(root.path().join("retained-custody.jsonl")).unwrap();
    assert!(original.contains("delete_requested"));
    assert!(!original.contains("\"kind\":\"released\""));
}

#[test]
fn passive_conversion_moves_unique_state_and_refuses_shared_original_scope() {
    let (_root, directory, execution, _) = retained(false);
    let mut recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let scope = recovery.recovery_scope().unwrap();
    let custody = scope.retain().unwrap();
    drop(scope);
    assert_eq!(
        recovery.into_readback().err(),
        Some(TaskRuntimeError::Uncertain)
    );
    custody.revalidate().unwrap();
    assert!(
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .is_err()
    );
    drop(custody);
    let recovery =
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .unwrap();
    let readback = recovery.into_readback().unwrap();
    assert_eq!(readback.prefix.records, 3);
    assert_eq!(readback.history.unresolved_resources().count(), 1);
    assert!(
        TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
            .is_ok()
    );
}
