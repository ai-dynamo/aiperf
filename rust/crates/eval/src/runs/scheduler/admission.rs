// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-only root ownership and durable eval-run-admission cut for cancellation.
//!
//! The root itself is published by `crate::runs::scheduler::publish_private_root`, which stages
//! the new directory inside a held owner-private staging directory and installs
//! it with an atomic no-replace rename. Exclusive `create_dir` followed by a
//! no-follow open and a device/inode comparison would not close the
//! create-to-open window, so it is not used for root creation.

use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Mutex,
};

use crate::runs::scheduler::EvalRunError;

/// Opening is deliberately not BeforeEvalRun: a failed append or sync cannot
/// downgrade an attempted admission into an empty pre-eval-run release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalRunAdmissionState {
    /// No eval-run Opened publication has been attempted.
    BeforeEvalRun,
    /// Creating and syncing the initial Opened record has begun.
    Opening,
    /// The Opened record and its directory entry are durably acknowledged.
    Admitted,
}

struct State {
    phase: EvalRunAdmissionState,
    is_root_created: bool,
    root: Option<File>,
    cleanup_deferred: Vec<PathBuf>,
}

/// A single fresh run's root authority, retained outside its owned eval run future.
/// This is neither a presentation observer nor a replacement for RunDirLock.
pub struct EvalRunAdmission {
    root: PathBuf,
    state: Mutex<State>,
}

impl EvalRunAdmission {
    /// Bind without creating or adopting any existing root.
    pub fn new(root: &Path) -> Result<Self, EvalRunError> {
        let root = std::path::absolute(root).map_err(|_| invalid())?;
        if aiperf_core::fsio::path::first_symlink_component(&root).is_some() {
            return Err(invalid());
        }
        Ok(Self {
            root,
            state: Mutex::new(State {
                phase: EvalRunAdmissionState::BeforeEvalRun,
                is_root_created: false,
                root: None,
                cleanup_deferred: Vec::new(),
            }),
        })
    }

    /// Read the actual admission cut, refusing lost or replaced owned roots.
    pub fn state(&self) -> Result<EvalRunAdmissionState, EvalRunError> {
        let state = self.state.lock().map_err(|_| invalid())?;
        if state.is_root_created {
            self.verify_root(&state)?;
        }
        Ok(state.phase)
    }

    /// Observed staging names whose cleanup was deferred. `None` means no
    /// successful publication receipt is stored, not proof that a root is absent.
    /// `Some(empty)` means no deferred cleanup was reported (Windows requested
    /// handle deletion); it does not prove a name is absent after return.
    /// These are not artifact paths, identity leases, or authority to remove a
    /// later occupant. This receipt survives root replacement but establishes no
    /// retained integrity. Convenience execution/child-wire channels do not carry
    /// this per-call receipt; retain this owner or inspect the admission result.
    pub fn cleanup_deferred(&self) -> Result<Option<Vec<PathBuf>>, EvalRunError> {
        let state = self.state.lock().map_err(|_| invalid())?;
        Ok(state
            .is_root_created
            .then(|| state.cleanup_deferred.clone()))
    }

    /// Exclusively create an unstarted root, or retain the same eval-run-created root.
    /// The caller must first drop the complete preparation/execution future.
    pub fn prepare_before_eval_run_root(&self) -> Result<(), EvalRunError> {
        let mut state = self.state.lock().map_err(|_| invalid())?;
        if state.phase != EvalRunAdmissionState::BeforeEvalRun {
            return Err(invalid());
        }
        if state.is_root_created {
            self.verify_root(&state)?;
            self.sync_root(&state)?;
        } else {
            self.create_root(&mut state)?;
        }
        // A journal not authored through Opening cannot authorize this fallback.
        match std::fs::symlink_metadata(self.root.join("journal.jsonl")) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            _ => Err(invalid()),
        }
    }

    pub(crate) fn create_eval_run_root(&self, root: &Path) -> Result<(), EvalRunError> {
        if std::path::absolute(root).map_err(|_| invalid())? != self.root {
            return Err(invalid());
        }
        let mut state = self.state.lock().map_err(|_| invalid())?;
        if state.phase != EvalRunAdmissionState::BeforeEvalRun || state.is_root_created {
            return Err(invalid());
        }
        self.create_root(&mut state)
    }

    fn create_root(&self, state: &mut State) -> Result<(), EvalRunError> {
        if aiperf_core::fsio::path::first_symlink_component(&self.root).is_some() {
            return Err(invalid());
        }
        // Atomic no-replace publication: the root is created and pinned inside a
        // held owner-private staging directory and only then installed at its
        // final name, and only if that name is absent. Exclusive `create_dir`
        // followed by an open and an identity comparison is not a substitute —
        // a substitution between those two operations makes both observations
        // name the successor — so this is the fence, not a nicety.
        let published = crate::runs::scheduler::publish_private_root(&self.root)?;
        // Ownership is claimed only after the install proved the destination
        // entry is this process's own inode. A refusal at any earlier point
        // leaves the destination untouched, and a later replacement is never
        // adopted or removed.
        state.is_root_created = true;
        state.cleanup_deferred = published.cleanup_deferred;
        state.root = Some(published.directory);
        self.verify_root(state)?;
        self.sync_root(state)
    }

    fn sync_root(&self, state: &State) -> Result<(), EvalRunError> {
        state
            .root
            .as_ref()
            .ok_or_else(invalid)?
            .sync_all()
            .map_err(|_| invalid())?;
        #[cfg(unix)]
        File::open(self.root.parent().ok_or_else(invalid)?)
            .and_then(|file| file.sync_all())
            .map_err(|_| invalid())?;
        Ok(())
    }

    fn verify_root(&self, state: &State) -> Result<(), EvalRunError> {
        let held = state
            .root
            .as_ref()
            .ok_or_else(invalid)?
            .metadata()
            .map_err(|_| invalid())?;
        let named = std::fs::symlink_metadata(&self.root).map_err(|_| invalid())?;
        if !held.is_dir() || !named.is_dir() {
            return Err(invalid());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // SAFETY: geteuid is a process-local identity query.
            if held.dev() != named.dev()
                || held.ino() != named.ino()
                || held.uid() != unsafe { libc::geteuid() }
                || held.mode() & 0o777 != 0o700
            {
                return Err(invalid());
            }
        }
        Ok(())
    }

    pub(crate) fn opening(&self) -> Result<(), EvalRunError> {
        let mut state = self.state.lock().map_err(|_| invalid())?;
        self.verify_root(&state)?;
        if state.phase != EvalRunAdmissionState::BeforeEvalRun {
            return Err(invalid());
        }
        state.phase = EvalRunAdmissionState::Opening;
        Ok(())
    }

    pub(crate) fn admitted(&self) -> Result<(), EvalRunError> {
        let mut state = self.state.lock().map_err(|_| invalid())?;
        self.verify_root(&state)?;
        if state.phase != EvalRunAdmissionState::Opening {
            return Err(invalid());
        }
        state.phase = EvalRunAdmissionState::Admitted;
        Ok(())
    }
    /// Original absolute admission label, not authority for subsequent pathname lookup.
    pub fn root_label(&self) -> &Path {
        &self.root
    }

    /// Clones the verified owned root while releasing the state mutex before return.
    pub fn directory(&self) -> Result<File, EvalRunError> {
        let state = self.state.lock().map_err(|_| invalid())?;
        self.verify_root(&state)?;
        state
            .root
            .as_ref()
            .ok_or_else(invalid)?
            .try_clone()
            .map_err(|_| invalid())
    }
}

fn invalid() -> EvalRunError {
    EvalRunError::Io("eval run admission root or durable opening is uncertain".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The adversarial case an exclusive `create_dir` cannot survive: the
    /// destination appears between root creation and adoption. The staged
    /// publication refuses it and never adopts or removes the successor.
    #[test]
    fn a_destination_that_appears_after_staging_is_refused_and_never_adopted() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let admission = EvalRunAdmission::new(&root).unwrap();
        let mut staged = aiperf_core::fsio::staged_dir::StagedDirectory::stage_for(&root).unwrap();
        // A concurrent actor wins the name with its own root.
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("evidence"), b"successor").unwrap();
        assert!(staged.install().is_err());
        assert_eq!(std::fs::read(root.join("evidence")).unwrap(), b"successor");
        // The admission owner refuses the same destination, and the successor
        // is still there: a refused admission never removes what it did not
        // create.
        assert!(admission.create_eval_run_root(&root).is_err());
        assert_eq!(std::fs::read(root.join("evidence")).unwrap(), b"successor");
        assert_eq!(
            admission.state().unwrap(),
            EvalRunAdmissionState::BeforeEvalRun
        );
    }

    /// The root remains owner-private and identity-stable. Unix preserves the
    /// empty staging entry rather than deleting a mutable parent name.
    #[test]
    fn the_published_root_is_owner_private_and_preserves_deferred_unix_staging() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let admission = EvalRunAdmission::new(&root).unwrap();
        admission.create_eval_run_root(&root).unwrap();
        // The held directory handle is only inspected by the unix identity
        // check below; gating the binding with it keeps the Windows build free
        // of an unused variable under `-D warnings`.
        #[cfg(unix)]
        let held = admission.directory().unwrap();
        let named = std::fs::symlink_metadata(&root).unwrap();
        assert!(named.is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(named.mode() & 0o777, 0o700);
            let held = held.metadata().unwrap();
            assert_eq!(held.dev(), named.dev());
            assert_eq!(held.ino(), named.ino());
        }
        let leftovers: Vec<_> = std::fs::read_dir(parent.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().starts_with(".aiperf-staging-"))
            .collect();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(leftovers.len(), 1, "{leftovers:?}");
            let staging = parent.path().join(&leftovers[0]);
            assert_eq!(
                admission.cleanup_deferred().unwrap(),
                Some(vec![staging.clone()])
            );
            assert_eq!(staging.metadata().unwrap().mode() & 0o777, 0o700);
            assert_eq!(staging.metadata().unwrap().uid(), unsafe {
                libc::geteuid()
            });
            assert_eq!(std::fs::read_dir(staging).unwrap().count(), 0);
        }
        #[cfg(windows)]
        {
            assert!(leftovers.is_empty(), "{leftovers:?}");
            assert_eq!(admission.cleanup_deferred().unwrap(), Some(Vec::new()));
        }
    }

    #[test]
    fn fresh_root_is_exclusive_and_never_fabricates_a_plan_or_journal() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let admission = EvalRunAdmission::new(&root).unwrap();
        assert!(!root.exists());
        assert!(admission.directory().is_err());
        assert_eq!(admission.cleanup_deferred().unwrap(), None);
        assert_eq!(
            admission.state().unwrap(),
            EvalRunAdmissionState::BeforeEvalRun
        );
        admission.prepare_before_eval_run_root().unwrap();
        admission.prepare_before_eval_run_root().unwrap();
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
        let held = admission.directory().unwrap();
        assert!(held.metadata().unwrap().is_dir());
        assert!(admission.state.try_lock().is_ok());
        assert_eq!(
            admission.root_label(),
            std::path::absolute(&root).unwrap().as_path()
        );
        let stranger = EvalRunAdmission::new(&root).unwrap();
        assert!(stranger.prepare_before_eval_run_root().is_err());
        assert!(stranger.create_eval_run_root(&root).is_err());
    }

    #[test]
    fn opening_and_admitted_never_downgrade_to_before_suite() {
        for admitted in [false, true] {
            let parent = tempfile::tempdir().unwrap();
            let root = parent.path().join("run");
            let admission = EvalRunAdmission::new(&root).unwrap();
            admission.create_eval_run_root(&root).unwrap();
            admission.opening().unwrap();
            if admitted {
                admission.admitted().unwrap();
            }
            assert_eq!(
                admission.state().unwrap(),
                if admitted {
                    EvalRunAdmissionState::Admitted
                } else {
                    EvalRunAdmissionState::Opening
                }
            );
            assert!(admission.prepare_before_eval_run_root().is_err());
            assert!(admission.opening().is_err());
            assert!(!root.join("journal.jsonl").exists());
        }
    }

    #[test]
    fn unexpected_journal_or_replaced_root_cannot_authorize_pre_suite_release() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("run");
        let admission = EvalRunAdmission::new(&root).unwrap();
        admission.create_eval_run_root(&root).unwrap();
        std::fs::write(root.join("journal.jsonl"), b"partial").unwrap();
        assert!(admission.prepare_before_eval_run_root().is_err());
        std::fs::rename(&root, parent.path().join("moved")).unwrap();
        assert!(admission.state().is_err());
        assert!(admission.directory().is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&root)
                .unwrap();
            assert!(admission.state().is_err());
            assert!(admission.directory().is_err());
            assert!(admission.prepare_before_eval_run_root().is_err());
        }
    }
}
