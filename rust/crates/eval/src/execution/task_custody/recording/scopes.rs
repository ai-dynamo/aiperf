// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sealed original role-directory access retaining the same journal and lock.

use super::*;

/// Pre-intent provider-binding scope minted only by an original fresh recorder.
/// It cannot be reconstructed from a directory, identity or retained readback.
pub struct TaskResourceAdmissionScope {
    custody: TaskResourceScopeRetention,
}

/// Cleanup-binding scope minted only by the original locked recovery owner.
/// Retention owns the same journal state, not a borrow blocking reconciliation.
pub struct TaskResourceRecoveryScope {
    custody: TaskResourceScopeRetention,
}

/// Owned read/binding access retaining the actual original journal lock and fold.
/// No public constructor, Clone or serde can turn a File/DTO into this authority.
/// It grants no task admission, provider deletion or runtime reconstruction.
pub struct TaskResourceScopeRetention {
    authority: ScopeAuthority,
    execution: TrialExecutionContext,
    role: TaskRole,
}

enum ScopeAuthority {
    Fresh(TaskResourceCustodyRecorder),
    Recovery {
        state: Rc<RefCell<RecoveryState>>,
        is_faulted: Rc<Cell<bool>>,
    },
}

impl TaskResourceAdmissionScope {
    pub(super) fn from_recorder(
        recorder: &TaskResourceCustodyRecorder,
    ) -> Result<Self, TaskRuntimeError> {
        let snapshot = recorder.snapshot()?;
        Ok(Self {
            custody: TaskResourceScopeRetention {
                authority: ScopeAuthority::Fresh(recorder.clone()),
                execution: snapshot.history.execution().clone(),
                role: snapshot.history.role(),
            },
        })
    }

    /// Retain the same original scope without extending its authority.
    pub fn retain(&self) -> Result<TaskResourceScopeRetention, TaskRuntimeError> {
        self.custody.retain()
    }

    /// Original execution whose fresh binding admitted this role directory.
    pub fn execution(&self) -> &TrialExecutionContext {
        self.custody.execution()
    }

    /// Original role, not a newly requested purpose.
    pub fn role(&self) -> TaskRole {
        self.custody.role()
    }

    /// Revalidate the actual named journal and committed bytes under its lock.
    pub fn revalidate(&self) -> Result<(), TaskRuntimeError> {
        self.custody.revalidate()
    }

    /// Lend the original directory only inside a synchronous validated operation.
    pub fn with_directory<T>(
        &self,
        apply: impl FnOnce(&File) -> Result<T, TaskRuntimeError>,
    ) -> Result<T, TaskRuntimeError> {
        self.custody.with_directory(apply)
    }
}

impl TaskResourceRecoveryScope {
    pub(super) fn from_recovery(
        recovery: &mut TaskResourceCustodyRecovery,
    ) -> Result<Self, TaskRuntimeError> {
        let snapshot = recovery.snapshot()?;
        Ok(Self {
            custody: TaskResourceScopeRetention {
                authority: ScopeAuthority::Recovery {
                    state: recovery.state.clone(),
                    is_faulted: recovery.is_faulted.clone(),
                },
                execution: snapshot.history.execution().clone(),
                role: snapshot.history.role(),
            },
        })
    }

    /// Retain actual original ownership without borrowing the mutable recovery.
    pub fn retain(&self) -> Result<TaskResourceScopeRetention, TaskRuntimeError> {
        self.custody.retain()
    }

    /// Original execution authenticated by the actual locked journal replay.
    #[cfg(any(test, feature = "test-util"))]
    pub fn execution(&self) -> &TrialExecutionContext {
        self.custody.execution()
    }

    /// Original recovered role, not a new operation admission.
    #[cfg(any(test, feature = "test-util"))]
    pub fn role(&self) -> TaskRole {
        self.custody.role()
    }

    /// Revalidate the same current original journal after qualification/effects.
    #[cfg(any(test, feature = "test-util"))]
    pub fn revalidate(&self) -> Result<(), TaskRuntimeError> {
        self.custody.revalidate()
    }

    /// Lend the original directory without holding a guard across an await.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_directory<T>(
        &self,
        apply: impl FnOnce(&File) -> Result<T, TaskRuntimeError>,
    ) -> Result<T, TaskRuntimeError> {
        self.custody.with_directory(apply)
    }
}

impl TaskResourceScopeRetention {
    fn retain(&self) -> Result<Self, TaskRuntimeError> {
        self.revalidate()?;
        let authority = match &self.authority {
            ScopeAuthority::Fresh(recorder) => ScopeAuthority::Fresh(recorder.clone()),
            ScopeAuthority::Recovery { state, is_faulted } => ScopeAuthority::Recovery {
                state: state.clone(),
                is_faulted: is_faulted.clone(),
            },
        };
        Ok(Self {
            authority,
            execution: self.execution.clone(),
            role: self.role,
        })
    }

    /// Immutable original execution, coupled to the retained journal owner.
    pub fn execution(&self) -> &TrialExecutionContext {
        &self.execution
    }

    /// Immutable original role, coupled to the retained journal owner.
    pub fn role(&self) -> TaskRole {
        self.role
    }

    /// Verify original named-entry identity and current committed bytes.
    pub fn revalidate(&self) -> Result<(), TaskRuntimeError> {
        self.with_directory(|_| Ok(()))
    }

    /// Perform synchronous descriptor-relative binding work with prefix checks
    /// before and after. Return no future borrowing this directory or guard;
    /// provider awaits happen only after this closure and its borrow finish.
    pub fn with_directory<T>(
        &self,
        apply: impl FnOnce(&File) -> Result<T, TaskRuntimeError>,
    ) -> Result<T, TaskRuntimeError> {
        match &self.authority {
            ScopeAuthority::Fresh(recorder) => recorder.with_state(|state| {
                with_original_directory(
                    &mut state.journal,
                    &state.history,
                    &recorder.is_faulted,
                    &self.execution,
                    self.role,
                    apply,
                )
            }),
            ScopeAuthority::Recovery { state, is_faulted } => {
                let mut state = state
                    .try_borrow_mut()
                    .map_err(|_| TaskRuntimeError::Uncertain)?;
                let RecoveryState {
                    journal, history, ..
                } = &mut *state;
                with_original_directory(
                    journal,
                    history,
                    is_faulted,
                    &self.execution,
                    self.role,
                    apply,
                )
            }
        }
    }
}

fn with_original_directory<T>(
    journal: &mut TaskCustodyJournal,
    history: &TaskResourceCustodyHistory,
    is_faulted: &Cell<bool>,
    execution: &TrialExecutionContext,
    role: TaskRole,
    apply: impl FnOnce(&File) -> Result<T, TaskRuntimeError>,
) -> Result<T, TaskRuntimeError> {
    if is_faulted.get() {
        return Err(TaskRuntimeError::Uncertain);
    }
    if history.execution() != execution || history.role() != role {
        is_faulted.set(true);
        return Err(TaskRuntimeError::Identity);
    }
    journal.committed_prefix().map_err(|_| {
        is_faulted.set(true);
        TaskRuntimeError::Uncertain
    })?;
    let result = apply(journal.directory());
    journal.committed_prefix().map_err(|_| {
        is_faulted.set(true);
        TaskRuntimeError::Uncertain
    })?;
    result
}
