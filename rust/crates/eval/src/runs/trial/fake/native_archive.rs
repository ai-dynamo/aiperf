// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit native-file effects under the fake helper's original installed root.
//! These fixtures do not execute a provider bootstrap or qualify SDK loadability.

use std::collections::BTreeMap;

use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::task::runtime::{OwnedTaskIdentity, TaskRuntimeError};

use super::FakeContainerState;

impl FakeContainerState {
    /// Script delivered bytes and protected loss for actual Agent commands in
    /// order. This models transport effects, not outcomes or runtime authority.
    pub fn script_agent_output(&self, task: &str, outputs: Vec<super::FakeAgentOutput>) {
        self.lock()
            .agent_output
            .insert(task.to_owned(), outputs.into());
    }

    /// Seed explicit synthetic native files only when the original helper installs
    /// its real private root. No caller supplies a root path or runtime authority.
    pub fn seed_private_root_files(
        &self,
        task: &str,
        files: BTreeMap<String, Vec<u8>>,
    ) -> Result<(), EvalExecutionError> {
        if task.is_empty()
            || files.is_empty()
            || files.keys().any(|path| {
                path.is_empty()
                    || path.starts_with('/')
                    || path.contains('\0')
                    || path
                        .split('/')
                        .any(|part| part.is_empty() || part == "." || part == "..")
            })
        {
            return Err(super::process_failure(
                "invalid native private-root fixture",
            ));
        }
        let mut inner = self.lock();
        if inner.private_root_files.contains_key(task)
            || inner
                .containers
                .values()
                .any(|container| container.task == task)
        {
            return Err(super::process_failure(
                "native private-root fixture already bound",
            ));
        }
        inner.private_root_files.insert(task.to_owned(), files);
        Ok(())
    }

    /// Exact synthetic payloads observed at the actual original helper export
    /// operation, not a replayed capture or evidence of consumer persistence.
    pub fn private_archive_payloads(&self) -> Vec<Vec<u8>> {
        self.lock().private_archive_payloads.clone()
    }

    /// Refuse the modeled helper's actual root-retirement operation. Physical
    /// container removal remains separate and cannot qualify the failed retirement.
    pub fn refuse_private_root_retirement(&self, task: &str) {
        self.lock()
            .refused_private_root_retirements
            .insert(task.to_owned());
    }
}

pub(super) fn seed(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    root: &str,
) -> Result<(), TaskRuntimeError> {
    let mut inner = state.lock();
    let task = inner
        .containers
        .get(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?
        .task
        .clone();
    let Some(files) = inner.private_root_files.get(&task).cloned() else {
        return Ok(());
    };
    let container = inner
        .containers
        .get_mut(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?;
    for (relative, bytes) in files {
        for (offset, _) in relative.match_indices('/') {
            container
                .artifact_directories
                .insert(format!("{root}/{}", &relative[..offset]));
        }
        let path = format!("{root}/{relative}");
        container.files.remove(&path);
        container.binary_files.insert(path, bytes);
    }
    inner.log.push(format!("private-root-seeded:{task}"));
    Ok(())
}

pub(super) fn exported(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
    bytes: &[u8],
) -> Result<(), TaskRuntimeError> {
    let mut inner = state.lock();
    let task = inner
        .containers
        .get(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?
        .task
        .clone();
    if inner.private_root_files.contains_key(&task) {
        inner.private_archive_payloads.push(bytes.to_vec());
        inner.log.push(format!("private-root-exported:{task}"));
    }
    Ok(())
}

pub(super) fn refuses_retirement(
    state: &FakeContainerState,
    target: &OwnedTaskIdentity,
) -> Result<bool, TaskRuntimeError> {
    let mut inner = state.lock();
    let task = inner
        .containers
        .get(&target.resource)
        .ok_or(TaskRuntimeError::Identity)?
        .task
        .clone();
    let refused = inner.refused_private_root_retirements.contains(&task);
    if refused {
        inner
            .log
            .push(format!("private-root-retirement-refused:{task}"));
    }
    Ok(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixtures_require_explicit_valid_registration_and_do_not_fabricate_exports() {
        let state = FakeContainerState::new(super::super::FakeScript::default());
        assert!(
            state
                .seed_private_root_files("task", BTreeMap::from([("../escape".into(), vec![1])]))
                .is_err()
        );
        let files = BTreeMap::from([("claude/projects/session.json".into(), b"{}".to_vec())]);
        state
            .seed_private_root_files("task", files.clone())
            .unwrap();
        assert!(state.seed_private_root_files("task", files).is_err());
        assert!(state.private_archive_payloads().is_empty());
        assert!(state.log().is_empty());
    }
}
