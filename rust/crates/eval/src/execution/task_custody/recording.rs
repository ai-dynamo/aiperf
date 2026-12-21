// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original live recording and locked cleanup-only recovery; readback is data.

use super::TaskCustodyJournal;
mod scopes;
use crate::execution::{Deadline, task_runtime::LocalBoxFuture};
use crate::model::wire::task::resource_custody::{
    TaskResourceCustodyEventV1 as Event, TaskResourceCustodyHistory,
};
use crate::model::wire::task::runtime::DeletionObservation;
use crate::model::wire::task::runtime::{
    OwnedTaskIdentity, TaskCustodyPrefix, TaskRole, TaskRuntimeError, TrialExecutionContext,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout;
pub use scopes::{
    TaskResourceAdmissionScope, TaskResourceRecoveryScope, TaskResourceScopeRetention,
};
use std::time::Duration;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    fs::File,
    io,
    rc::Rc,
};

#[cfg(test)]
type AfterAppend = Rc<dyn Fn(&Event)>;

struct State {
    journal: TaskCustodyJournal,
    history: TaskResourceCustodyHistory,
    admitted: BTreeMap<String, Admitted>,
    #[cfg(test)]
    after_append: Option<AfterAppend>,
}

#[derive(PartialEq, Eq)]
struct Admitted {
    identity: OwnedTaskIdentity,
    has_topology: bool,
}

/// Fresh locked recording shared only by the original worker's live close owners.
/// Existing journal readback never constructs this writer or a provider handle.
#[derive(Clone)]
pub struct TaskResourceCustodyRecorder {
    state: Rc<RefCell<State>>,
    is_faulted: Rc<Cell<bool>>,
}

/// Descriptive retained bytes and replay state, never live resource authority.
#[derive(Clone)]
pub struct TaskResourceCustodyReadback {
    /// Validated original event prefix under its held lock at read time.
    pub prefix: TaskCustodyPrefix,
    /// Pure logical/resource history, without a writer or provider handle.
    pub history: TaskResourceCustodyHistory,
}

/// Original existing journal lock retained for cleanup-only reconciliation.
/// This is acquired from actual protected storage and an independently validated
/// execution/role, never from passive readback. It does not recreate admission,
/// a runtime, provider deletion authority or proof that resources were released.
pub struct TaskResourceCustodyRecovery {
    state: Rc<RefCell<RecoveryState>>,
    execution: TrialExecutionContext,
    role: TaskRole,
    is_faulted: Rc<Cell<bool>>,
}

struct RecoveryState {
    journal: TaskCustodyJournal,
    history: TaskResourceCustodyHistory,
    prefix: TaskCustodyPrefix,
}

/// Borrow of one original locked recovery scope and its exact unresolved generation.
/// Only the recovery owner mints this target. It grants no admission, runtime,
/// command or independent provider/run ownership; the backend must qualify those.
pub struct TaskResourceCleanupTarget<'scope> {
    recovery: &'scope TaskResourceCustodyRecovery,
    identity: &'scope OwnedTaskIdentity,
    is_current: bool,
}

impl TaskResourceCleanupTarget<'_> {
    /// Exact recorded generation selected in original predecessor-first order.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        self.identity
    }

    /// Original logical scope retained by the locked recovery owner.
    pub fn execution(&self) -> &TrialExecutionContext {
        &self.recovery.execution
    }

    /// Original role retained by the locked recovery owner.
    pub fn role(&self) -> TaskRole {
        self.recovery.role
    }

    /// Whether this is the current identity, not a superseded predecessor.
    pub fn is_current(&self) -> bool {
        self.is_current
    }
}

/// Independently qualified cleanup-only provider owner, never a decoded runtime.
/// Implementations must prove exact run/provider/generation ownership and resolved
/// create ambiguity before returning qualified absence, not just delete ACK/404.
/// Dropped or deadline-expired effects remain unresolved in the original journal.
pub trait TaskResourceCleanupBackend {
    /// Delete only this borrowed original target and return actual provider evidence.
    fn delete<'a>(
        &'a self,
        target: TaskResourceCleanupTarget<'a>,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>>;
}

/// Keep a storage fault in the uncertainty class while naming its bounded OS
/// error class, so a failed custody reopen reports which storage fault it hit.
fn storage_uncertain(error: io::Error) -> TaskRuntimeError {
    TaskRuntimeError::UncertainStorage(error.kind())
}

impl TaskResourceCustodyRecovery {
    /// Retain the actual original journal lock after strict bound replay.
    /// The caller retains the original run/pass owner and supplies its independently
    /// validated scope. Missing storage is never replaced or treated as no effects.
    ///
    /// Storage faults stay the uncertainty class, but each one names the bounded
    /// OS error class it observed. Collapsing them into [`TaskRuntimeError::Uncertain`]
    /// made an intermittent reopen failure (a contended lock and a missing journal
    /// are indistinguishable that way) undiagnosable at the call site.
    pub fn open_existing(
        directory: &File,
        execution: &TrialExecutionContext,
        role: TaskRole,
    ) -> Result<Self, TaskRuntimeError> {
        let (mut journal, events) =
            TaskCustodyJournal::open_existing::<Event>(directory).map_err(storage_uncertain)?;
        let history = TaskResourceCustodyHistory::from_events(events)?;
        if history.execution() != execution || history.role() != role {
            return Err(TaskRuntimeError::Identity);
        }
        let prefix = journal.committed_prefix().map_err(storage_uncertain)?;
        Ok(Self {
            execution: history.execution().clone(),
            role: history.role(),
            state: Rc::new(RefCell::new(RecoveryState {
                journal,
                history,
                prefix,
            })),
            is_faulted: Rc::new(Cell::new(false)),
        })
    }

    /// Recheck original named-entry identity and bytes while retaining its lock.
    /// These observations alone grant no provider or resource-release authority.
    pub fn snapshot(&mut self) -> Result<TaskResourceCustodyReadback, TaskRuntimeError> {
        self.state
            .try_borrow_mut()
            .map_err(|_| TaskRuntimeError::Uncertain)?
            .snapshot(&self.is_faulted)
    }

    fn revalidate(&mut self) -> Result<(), TaskRuntimeError> {
        self.state
            .try_borrow_mut()
            .map_err(|_| TaskRuntimeError::Uncertain)?
            .revalidate(&self.is_faulted)
    }

    fn into_readback(self) -> Result<TaskResourceCustodyReadback, TaskRuntimeError> {
        let state = Rc::try_unwrap(self.state)
            .map_err(|_| TaskRuntimeError::Uncertain)?
            .into_inner();
        Ok(TaskResourceCustodyReadback {
            prefix: state.prefix,
            history: state.history,
        })
    }

    /// Reconcile the actual original journal through a separately qualified backend.
    /// The caller retains run/pass ownership and its original deadline/cancellation
    /// policy. No timeout budget, resource admission or provider handle is invented.
    /// Partial releases are durable; expiry/refusal never means remaining closure.
    pub fn reconcile<'a>(
        &'a mut self,
        backend: &'a dyn TaskResourceCleanupBackend,
        clock: &'a Rc<dyn Clock>,
        deadline: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskResourceCustodyReadback, TaskRuntimeError>> {
        Box::pin(async move {
            loop {
                let snapshot = self.snapshot()?;
                let Some((ordinal, current, is_delete_requested)) =
                    snapshot.history.pending_resources().next().map(|pending| {
                        (
                            pending.ordinal(),
                            pending.current().clone(),
                            pending.is_delete_requested(),
                        )
                    })
                else {
                    return self.snapshot();
                };
                deadline
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?;
                if !is_delete_requested {
                    self.record_cleanup(&Event::DeleteRequested {
                        ordinal,
                        identity: current.clone(),
                    })?;
                }
                let snapshot = self.snapshot()?;
                let identity = snapshot
                    .history
                    .pending_resources()
                    .next()
                    .and_then(|pending| pending.generations().next().cloned())
                    .ok_or_else(|| {
                        self.is_faulted.set(true);
                        TaskRuntimeError::Uncertain
                    })?;
                self.delete_generation(backend, clock, deadline, &identity, identity == current)
                    .await?;
                self.record_cleanup(&Event::Released { ordinal, identity })?;
            }
        })
    }

    fn record_cleanup(&mut self, event: &Event) -> Result<(), TaskRuntimeError> {
        self.revalidate()?;
        {
            let mut state = self
                .state
                .try_borrow_mut()
                .map_err(|_| TaskRuntimeError::Uncertain)?;
            let RecoveryState {
                journal, history, ..
            } = &mut *state;
            append_transition(journal, history, event, &self.is_faulted)?;
        }
        self.revalidate()?;
        Ok(())
    }

    async fn delete_generation(
        &mut self,
        backend: &dyn TaskResourceCleanupBackend,
        clock: &Rc<dyn Clock>,
        deadline: &Deadline,
        identity: &OwnedTaskIdentity,
        is_current: bool,
    ) -> Result<(), TaskRuntimeError> {
        let mut retry_wait = Duration::from_millis(100);
        loop {
            self.revalidate()?;
            let remaining = deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            let target = TaskResourceCleanupTarget {
                recovery: self,
                identity,
                is_current,
            };
            let observed = timeout(clock, cleanup_nanos(remaining), backend.delete(target)).await;
            self.revalidate()?;
            match observed.map_err(|_| TaskRuntimeError::Deadline)? {
                Ok(deleted) if deleted.is_absent => return Ok(()),
                Ok(_) => {}
                Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => {}
                Err(error) => {
                    return Err(error);
                }
            }
            let remaining = deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            clock
                .clone()
                .sleep(cleanup_nanos(retry_wait.min(remaining)))
                .await;
            retry_wait = retry_wait.saturating_mul(2).min(Duration::from_secs(1));
        }
    }

    /// Mint a cleanup-only directory scope from this actual retained journal owner.
    /// Its owned retention does not borrow this mutable recovery across awaits.
    pub fn recovery_scope(&mut self) -> Result<TaskResourceRecoveryScope, TaskRuntimeError> {
        TaskResourceRecoveryScope::from_recovery(self)
    }
}

impl TaskResourceCustodyRecorder {
    /// Commit a fresh binding without adopting any existing or uncertain journal.
    pub fn create_new(
        directory: &File,
        execution: TrialExecutionContext,
        role: TaskRole,
    ) -> Result<Self, TaskRuntimeError> {
        let binding = Event::binding(execution, role);
        let history = TaskResourceCustodyHistory::from_events([binding.clone()])?;
        let mut journal =
            TaskCustodyJournal::create_new(directory).map_err(|_| TaskRuntimeError::Uncertain)?;
        journal
            .append(&binding)
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        Ok(Self {
            state: Rc::new(RefCell::new(State {
                journal,
                history,
                admitted: BTreeMap::new(),
                #[cfg(test)]
                after_append: None,
            })),
            is_faulted: Rc::new(Cell::new(false)),
        })
    }

    /// Read exact retained scope and bytes without constructing a live writer.
    /// The returned data cannot be installed as original factory admission custody.
    pub fn read_existing(
        directory: &File,
        execution: &TrialExecutionContext,
        role: TaskRole,
    ) -> Result<TaskResourceCustodyReadback, TaskRuntimeError> {
        TaskResourceCustodyRecovery::open_existing(directory, execution, role)
            .and_then(TaskResourceCustodyRecovery::into_readback)
    }

    /// Inspect this original writer after owned work drains; failure fences new effects.
    pub fn snapshot(&self) -> Result<TaskResourceCustodyReadback, TaskRuntimeError> {
        self.with_state(|state| {
            let prefix = state.journal.committed_prefix().map_err(|_| {
                self.is_faulted.set(true);
                TaskRuntimeError::Uncertain
            })?;
            Ok(TaskResourceCustodyReadback {
                prefix,
                history: state.history.clone(),
            })
        })
    }

    pub(crate) fn validate_scope(
        &self,
        execution: Option<&TrialExecutionContext>,
        role: TaskRole,
    ) -> Result<(), TaskRuntimeError> {
        self.with_state(|state| {
            if execution != Some(state.history.execution()) || state.history.role() != role {
                return Err(TaskRuntimeError::Identity);
            }
            Ok(())
        })
    }

    pub(crate) fn register_admission(
        &self,
        identity: &OwnedTaskIdentity,
        has_topology: bool,
    ) -> Result<(), TaskRuntimeError> {
        self.with_state(|state| {
            let admitted = Admitted {
                identity: identity.clone(),
                has_topology,
            };
            if state
                .admitted
                .get(&identity.task_id)
                .is_some_and(|original| original != &admitted)
            {
                return Err(TaskRuntimeError::Identity);
            }
            state.admitted.insert(identity.task_id.clone(), admitted);
            Ok(())
        })
    }

    pub(crate) fn begin_create(
        &self,
        identity: &OwnedTaskIdentity,
        has_topology: bool,
    ) -> Result<u64, TaskRuntimeError> {
        self.with_state(|state| {
            let admitted = state
                .admitted
                .get(&identity.task_id)
                .ok_or(TaskRuntimeError::Identity)?;
            if admitted.identity != *identity || admitted.has_topology != has_topology {
                return Err(TaskRuntimeError::Identity);
            }
            let ordinal = state.history.next_create_ordinal(&identity.task_id)?;
            state.record(
                &Event::CreateIntent {
                    ordinal,
                    has_topology,
                    identity: identity.clone(),
                },
                &self.is_faulted,
            )?;
            Ok(ordinal)
        })
    }

    pub(crate) fn observed(
        &self,
        ordinal: u64,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), TaskRuntimeError> {
        self.with_state(|state| {
            if state.history.has_observed_identity(ordinal, identity) {
                return Ok(());
            }
            state.record(
                &Event::Observed {
                    ordinal,
                    identity: identity.clone(),
                },
                &self.is_faulted,
            )
        })
    }

    pub(crate) fn create_refused(
        &self,
        ordinal: u64,
        task_id: &str,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::CreateRefused {
            ordinal,
            task_id: task_id.into(),
        })
    }

    pub(crate) fn create_not_started(
        &self,
        ordinal: u64,
        task_id: &str,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::CreateNotStarted {
            ordinal,
            task_id: task_id.into(),
        })
    }

    pub(crate) fn activated(
        &self,
        ordinal: u64,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::Activated {
            ordinal,
            identity: identity.clone(),
        })
    }

    /// Record one followed recreate transition. Custody re-binds to the new
    /// generation; the transition records both identities and both resolved
    /// image identities, so a tag move across the recreate is never silent.
    pub(crate) fn recreated(
        &self,
        ordinal: u64,
        transition: &crate::model::wire::task::runtime::RecreateTransition,
        identity: &OwnedTaskIdentity,
        observed_at_ns: i64,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::Recreated {
            ordinal,
            transition: Box::new(
                crate::model::wire::task::resource_custody::RecreateTransitionRecord {
                    previous_identity: transition.previous_identity.clone(),
                    identity: identity.clone(),
                    previous_image_id: transition.previous_image_id.clone(),
                    observed_image_id: transition.observed_image_id.clone(),
                    previous_generation_retired: transition.previous_generation_retired,
                    previous_generation_absent: transition.previous_generation_absent,
                    previous_started_at: transition.previous_started_at.clone(),
                    observed_started_at: transition.observed_started_at.clone(),
                    previous_restart_count: transition.previous_restart_count,
                    observed_restart_count: transition.observed_restart_count,
                    observed_at_ns,
                },
            ),
        })
    }

    /// Record one followed same-generation restart transition. The identity
    /// must equal the retained pin; the transition fields carry the evidence.
    pub(crate) fn restarted(
        &self,
        ordinal: u64,
        identity: &OwnedTaskIdentity,
        transition: &crate::model::wire::task::runtime::RestartTransition,
        observed_at_ns: i64,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::Restarted {
            ordinal,
            identity: identity.clone(),
            previous_started_at: transition.previous_started_at.clone(),
            observed_started_at: transition.observed_started_at.clone(),
            previous_restart_count: transition.previous_restart_count,
            observed_restart_count: transition.observed_restart_count,
            observed_at_ns,
        })
    }

    pub(crate) fn delete_requested(
        &self,
        ordinal: u64,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::DeleteRequested {
            ordinal,
            identity: identity.clone(),
        })
    }

    pub(crate) fn released(
        &self,
        ordinal: u64,
        identity: &OwnedTaskIdentity,
    ) -> Result<(), TaskRuntimeError> {
        self.record(Event::Released {
            ordinal,
            identity: identity.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn set_after_append_hook(
        &self,
        hook: impl Fn(&Event) + 'static,
    ) -> Result<(), TaskRuntimeError> {
        self.with_state(|state| {
            state.after_append = Some(Rc::new(hook));
            Ok(())
        })
    }

    pub(crate) fn fault_flag(&self) -> Rc<Cell<bool>> {
        self.is_faulted.clone()
    }
    pub(crate) fn is_faulted(&self) -> bool {
        self.is_faulted.get()
    }

    fn record(&self, event: Event) -> Result<(), TaskRuntimeError> {
        self.with_state(|state| state.record(&event, &self.is_faulted))
    }

    fn with_state<T>(
        &self,
        apply: impl FnOnce(&mut State) -> Result<T, TaskRuntimeError>,
    ) -> Result<T, TaskRuntimeError> {
        if self.is_faulted.get() {
            return Err(TaskRuntimeError::Uncertain);
        }
        let mut state = self
            .state
            .try_borrow_mut()
            .map_err(|_| TaskRuntimeError::Uncertain)?;
        apply(&mut state)
    }

    /// Mint pre-intent binding access only from this original fresh recorder.
    pub fn admission_scope(&self) -> Result<TaskResourceAdmissionScope, TaskRuntimeError> {
        TaskResourceAdmissionScope::from_recorder(self)
    }

    /// Validate exact original terminal accounting and return its held prefix.
    /// This is not retirement authority: only the original terminal actor/guard
    /// can establish no future create plus actual private/provider cleanup.
    /// None requires no original intent; Some requires the exact terminal call.
    pub(crate) fn terminal_preparation_prefix(
        &self,
        identity: &OwnedTaskIdentity,
        ordinal: Option<u64>,
    ) -> Result<TaskCustodyPrefix, TaskRuntimeError> {
        use crate::model::wire::task::resource_custody::TaskResourceCustodyTerminalObservation as Terminal;
        self.with_state(|state| {
            let before = state.journal.committed_prefix().map_err(|_| {
                self.is_faulted.set(true);
                TaskRuntimeError::Uncertain
            })?;
            let validation = if ordinal.is_none()
                && state
                    .admitted
                    .get(&identity.task_id)
                    .is_some_and(|original| original.identity != *identity)
            {
                Err(TaskRuntimeError::Identity)
            } else {
                state
                    .history
                    .terminal_observation(identity)
                    .and_then(|observed| match (ordinal, observed) {
                        (None, Terminal::NoCreateIntent) => Ok(()),
                        (
                            Some(expected),
                            Terminal::NotCreated { ordinal, .. }
                            | Terminal::Released { ordinal, .. },
                        ) if expected == ordinal => Ok(()),
                        _ => Err(TaskRuntimeError::Identity),
                    })
            };
            let after = state.journal.committed_prefix().map_err(|_| {
                self.is_faulted.set(true);
                TaskRuntimeError::Uncertain
            })?;
            if before != after {
                self.is_faulted.set(true);
                return Err(TaskRuntimeError::Uncertain);
            }
            validation.map(|()| after)
        })
    }
}

impl RecoveryState {
    fn snapshot(
        &mut self,
        is_faulted: &Cell<bool>,
    ) -> Result<TaskResourceCustodyReadback, TaskRuntimeError> {
        self.revalidate(is_faulted)?;
        Ok(TaskResourceCustodyReadback {
            prefix: self.prefix.clone(),
            history: self.history.clone(),
        })
    }

    fn revalidate(&mut self, is_faulted: &Cell<bool>) -> Result<(), TaskRuntimeError> {
        if is_faulted.get() {
            return Err(TaskRuntimeError::Uncertain);
        }
        self.prefix = self.journal.committed_prefix().map_err(|_| {
            is_faulted.set(true);
            TaskRuntimeError::Uncertain
        })?;
        Ok(())
    }
}

fn append_transition(
    journal: &mut TaskCustodyJournal,
    history: &mut TaskResourceCustodyHistory,
    event: &Event,
    is_faulted: &Cell<bool>,
) -> Result<(), TaskRuntimeError> {
    let mut next = history.clone();
    next.apply(event).inspect_err(|_| is_faulted.set(true))?;
    if journal.append(event).is_err() {
        is_faulted.set(true);
        return Err(TaskRuntimeError::Uncertain);
    }
    *history = next;
    Ok(())
}

fn cleanup_nanos(duration: Duration) -> i64 {
    duration.as_nanos().min(i64::MAX as u128) as i64
}

impl State {
    fn record(&mut self, event: &Event, is_faulted: &Cell<bool>) -> Result<(), TaskRuntimeError> {
        append_transition(&mut self.journal, &mut self.history, event, is_faulted)?;
        #[cfg(test)]
        if let Some(after_append) = &self.after_append {
            after_append(event);
        }
        Ok(())
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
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

    /// A storage fault keeps the uncertainty class but names its bounded OS
    /// error class. Without this, an intermittent reopen failure is
    /// indistinguishable from every other custody uncertainty at the call site:
    /// a contended journal lock and a missing journal both surfaced as the
    /// opaque `Uncertain`.
    #[test]
    fn storage_faults_name_their_bounded_cause() {
        let (_root, directory, execution, identity) = fixture();
        assert_eq!(
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .err(),
            Some(TaskRuntimeError::UncertainStorage(
                std::io::ErrorKind::NotFound
            )),
            "a missing journal names its absence"
        );
        let recorder = TaskResourceCustodyRecorder::create_new(
            &directory,
            execution.clone(),
            TaskRole::Verifier,
        )
        .unwrap();
        recorder.register_admission(&identity, false).unwrap();
        assert_eq!(
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .err(),
            Some(TaskRuntimeError::UncertainStorage(
                std::io::ErrorKind::WouldBlock
            )),
            "a journal lock still held elsewhere names its contention"
        );
        // The named cause stays in the uncertainty class, so classification is
        // unchanged; the diagnosis is specific.
        assert!(TaskRuntimeError::Uncertain.is_uncertain());
        assert!(TaskRuntimeError::UncertainStorage(std::io::ErrorKind::WouldBlock).is_uncertain());
        assert!(!TaskRuntimeError::Identity.is_uncertain());
        assert!(
            TaskRuntimeError::UncertainStorage(std::io::ErrorKind::WouldBlock)
                .to_string()
                .contains("WouldBlock"),
            "the bounded cause reaches the rendered diagnostic"
        );
    }

    #[test]
    fn recovery_scope_retains_original_lock_without_recreating_live_admission() {
        let (root, directory, execution, identity) = fixture();
        assert!(
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .is_err()
        );
        assert!(!root.path().join("task-custody.jsonl").exists());
        let recorder = TaskResourceCustodyRecorder::create_new(
            &directory,
            execution.clone(),
            TaskRole::Verifier,
        )
        .unwrap();
        recorder.register_admission(&identity, false).unwrap();
        recorder.begin_create(&identity, false).unwrap();
        let original = recorder.snapshot().unwrap();
        assert!(
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .is_err()
        );
        drop(recorder);
        let bytes = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
        let mut foreign = execution.clone();
        foreign.generation += 1;
        assert!(matches!(
            TaskResourceCustodyRecovery::open_existing(&directory, &foreign, TaskRole::Verifier),
            Err(TaskRuntimeError::Identity)
        ));
        assert!(matches!(
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Agent),
            Err(TaskRuntimeError::Identity)
        ));
        let mut recovery =
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .unwrap();
        assert!(
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
                .is_err()
        );
        let observed = recovery.snapshot().unwrap();
        assert_eq!(observed.prefix, original.prefix);
        assert_eq!(observed.history.execution(), &execution);
        assert_eq!(observed.history.role(), TaskRole::Verifier);
        assert_eq!(
            observed.history.unresolved_resources().collect::<Vec<_>>(),
            vec![&identity]
        );
        drop(recovery);
        let passive =
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
                .unwrap();
        assert_eq!(passive.prefix, original.prefix);
        assert_eq!(
            std::fs::read(root.path().join("task-custody.jsonl")).unwrap(),
            bytes
        );
    }

    #[test]
    fn recovery_scope_rejects_identical_named_replacement_without_repair() {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        let (root, directory, execution, _) = fixture();
        let recorder = TaskResourceCustodyRecorder::create_new(
            &directory,
            execution.clone(),
            TaskRole::Verifier,
        )
        .unwrap();
        drop(recorder);
        let mut recovery =
            TaskResourceCustodyRecovery::open_existing(&directory, &execution, TaskRole::Verifier)
                .unwrap();
        let named = root.path().join("task-custody.jsonl");
        let original = std::fs::read(&named).unwrap();
        std::fs::rename(&named, root.path().join("original-custody.jsonl")).unwrap();
        let mut replacement = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&named)
            .unwrap();
        replacement.write_all(&original).unwrap();
        replacement.sync_all().unwrap();
        assert!(recovery.snapshot().is_err());
        assert!(
            recovery.snapshot().is_err(),
            "the original journal stays faulted"
        );
        assert_eq!(std::fs::read(named).unwrap(), original);
    }

    #[test]
    fn fresh_writer_and_retained_readback_keep_distinct_authority() {
        let (root, directory, execution, mut identity) = fixture();
        let recorder = TaskResourceCustodyRecorder::create_new(
            &directory,
            execution.clone(),
            TaskRole::Verifier,
        )
        .unwrap();
        assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
        assert!(
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
                .is_err()
        );
        recorder
            .validate_scope(Some(&execution), TaskRole::Verifier)
            .unwrap();
        recorder.register_admission(&identity, false).unwrap();
        let ordinal = recorder.begin_create(&identity, false).unwrap();
        assert_eq!(ordinal, 0);
        assert_eq!(recorder.snapshot().unwrap().prefix.records, 2);
        identity.generation = "observed-generation".into();
        recorder.observed(ordinal, &identity).unwrap();
        recorder.observed(ordinal, &identity).unwrap();
        assert_eq!(recorder.snapshot().unwrap().prefix.records, 3);
        recorder.delete_requested(ordinal, &identity).unwrap();
        recorder.released(ordinal, &identity).unwrap();
        let snapshot = recorder.snapshot().unwrap();
        assert_eq!(snapshot.prefix.records, 5);
        assert_eq!(snapshot.history.unresolved_resources().count(), 0);
        drop(recorder);
        let replay =
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
                .unwrap();
        assert_eq!(replay.prefix, snapshot.prefix);
        assert_eq!(replay.history.unresolved_resources().count(), 0);
        let before = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
        assert!(
            TaskResourceCustodyRecorder::create_new(
                &directory,
                execution.clone(),
                TaskRole::Verifier
            )
            .is_err()
        );
        assert!(
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Agent)
                .is_err()
        );
        assert_eq!(
            std::fs::read(root.path().join("task-custody.jsonl")).unwrap(),
            before
        );
    }

    #[test]
    fn followed_restart_records_and_readback_replays_the_transition() {
        let (root, directory, execution, mut identity) = fixture();
        let recorder = TaskResourceCustodyRecorder::create_new(
            &directory,
            execution.clone(),
            TaskRole::Verifier,
        )
        .unwrap();
        recorder.register_admission(&identity, false).unwrap();
        let ordinal = recorder.begin_create(&identity, false).unwrap();
        identity.generation = "observed-generation".into();
        recorder.observed(ordinal, &identity).unwrap();
        let transition = crate::model::wire::task::runtime::RestartTransition {
            previous_started_at: "2026-10-23T00:00:00Z".into(),
            observed_started_at: "2026-10-23T01:00:00Z".into(),
            previous_restart_count: 0,
            observed_restart_count: 1,
        };
        recorder
            .restarted(ordinal, &identity, &transition, 42)
            .unwrap();
        // A duplicate or identity-mutating transition is refused by the fold
        // (covered in the contracts tests); a refused record faults the live
        // writer, so only valid transitions are appended here.
        recorder.delete_requested(ordinal, &identity).unwrap();
        recorder.released(ordinal, &identity).unwrap();
        drop(recorder);
        let replay =
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
                .unwrap();
        assert_eq!(replay.history.unresolved_resources().count(), 0);
        let bytes = std::fs::read(root.path().join("task-custody.jsonl")).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("\"kind\":\"restarted\""));
        assert!(text.contains("\"observed_started_at\":\"2026-10-23T01:00:00Z\""));
    }

    #[test]
    fn mismatched_scope_or_unregistered_preparation_cannot_publish_intent() {
        let (root, directory, execution, identity) = fixture();
        assert!(
            TaskResourceCustodyRecorder::read_existing(&directory, &execution, TaskRole::Verifier)
                .is_err()
        );
        assert!(!root.path().join("task-custody.jsonl").exists());
        let recorder = TaskResourceCustodyRecorder::create_new(
            &directory,
            execution.clone(),
            TaskRole::Verifier,
        )
        .unwrap();
        let mut wrong = execution.clone();
        wrong.generation += 1;
        assert!(recorder.validate_scope(None, TaskRole::Verifier).is_err());
        assert!(
            recorder
                .validate_scope(Some(&wrong), TaskRole::Verifier)
                .is_err()
        );
        assert!(
            recorder
                .validate_scope(Some(&execution), TaskRole::Agent)
                .is_err()
        );
        assert!(recorder.begin_create(&identity, false).is_err());
        recorder.register_admission(&identity, false).unwrap();
        assert!(recorder.begin_create(&identity, true).is_err());
        let mut foreign = identity.clone();
        foreign.image = "foreign-image".into();
        assert!(recorder.register_admission(&foreign, false).is_err());
        assert!(recorder.begin_create(&foreign, false).is_err());
        assert_eq!(recorder.snapshot().unwrap().prefix.records, 1);
    }

    #[test]
    fn failed_observation_append_fences_the_scope_without_adopting_uncommitted_state() {
        let (root, directory, execution, mut identity) = fixture();
        let recorder =
            TaskResourceCustodyRecorder::create_new(&directory, execution, TaskRole::Verifier)
                .unwrap();
        recorder.register_admission(&identity, false).unwrap();
        let ordinal = recorder.begin_create(&identity, false).unwrap();
        let path = root.path().join("task-custody.jsonl");
        let retained = root.path().join("retained.jsonl");
        let before = std::fs::read(&path).unwrap();
        std::fs::rename(&path, &retained).unwrap();
        let fence = recorder.fault_flag();
        identity.generation = "observed-generation".into();
        assert_eq!(
            recorder.observed(ordinal, &identity),
            Err(TaskRuntimeError::Uncertain)
        );
        assert!(fence.get());
        assert!(recorder.snapshot().is_err());
        assert!(recorder.begin_create(&identity, false).is_err());
        assert_eq!(std::fs::read(&retained).unwrap(), before);
        let state = recorder.state.borrow();
        let pending = state.history.unresolved_resources().next().unwrap();
        assert!(pending.generation.is_empty());
    }

    #[test]
    fn same_length_snapshot_mutation_poison_reaches_the_original_admission_fence() {
        let (root, directory, execution, identity) = fixture();
        let recorder =
            TaskResourceCustodyRecorder::create_new(&directory, execution, TaskRole::Verifier)
                .unwrap();
        recorder.register_admission(&identity, false).unwrap();
        let fence = recorder.fault_flag();
        let path = root.path().join("task-custody.jsonl");
        let original = std::fs::read_to_string(&path).unwrap();
        let changed = original.replacen("\"profile\":\"model\"", "\"profile\":\"other\"", 1);
        assert_ne!(changed, original);
        assert_eq!(changed.len(), original.len());
        std::fs::write(&path, changed.as_bytes()).unwrap();
        assert!(recorder.snapshot().is_err());
        assert!(fence.get());
        assert!(recorder.begin_create(&identity, false).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), changed.as_bytes());
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
#[path = "recording/cleanup_tests.rs"]
mod cleanup_tests;

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
#[path = "recording/terminal_prefix_tests.rs"]
mod terminal_prefix_tests;
