// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared requested and effective command-context admission.

use std::collections::BTreeMap;

use super::{TaskContextRequest, TaskHomePolicy, TaskUserResolution};
use crate::model::wire::task::runtime::{TaskCommandContext, TaskRuntimeError};
use aiperf_workloads::agent::api::environment::SecretValue;

/// Selected command inputs for one window, never serialized or diagnostic output.
/// Defaults select the provider/image baseline, not the preceding window's overlay.
#[derive(Clone, Default)]
pub struct TaskWindowInputs {
    /// Explicit authored user; absence preserves the provider/image default.
    pub user: Option<String>,
    /// Explicit effective cwd; absence selects the provider/image working directory.
    pub cwd: Option<String>,
    /// Complete current-window public overlay over the provider/image environment.
    pub environment: BTreeMap<String, String>,
    /// Agent-only provider delivery, separate from task-private phase values.
    pub agent_secret_environment: BTreeMap<String, SecretValue>,
    /// Explicit control-secret provenance, never inferred from delivery classification.
    pub control_redactions: Vec<SecretValue>,
}

impl TaskWindowInputs {
    pub(super) fn validate(&self, task_id: &str) -> Result<(), TaskRuntimeError> {
        // The synthetic identity/cwd only check framing before provider effects;
        // they never authorize execution or substitute for observed defaults.
        let mut request = TaskContextRequest {
            user: TaskUserResolution::Lookup(self.user.clone().unwrap_or_else(|| "0".into())),
            cwd: self.cwd.clone().unwrap_or_else(|| "/".into()),
            environment: self.environment.clone(),
            home_policy: TaskHomePolicy::Preserve,
        };
        validate_context_request(task_id, &request)?;
        request.environment.extend(
            self.agent_secret_environment
                .iter()
                .map(|(name, value)| (name.clone(), value.exposed().to_owned())),
        );
        validate_context_request(task_id, &request)
    }

    pub(super) fn compose(&self, mut base: TaskContextRequest) -> TaskContextRequest {
        if let Some(user) = &self.user {
            base.user = TaskUserResolution::Lookup(user.clone());
        }
        if let Some(cwd) = &self.cwd {
            base.cwd = cwd.clone();
        }
        base.environment.extend(self.environment.clone());
        base
    }
}

/// Syntactic bounded framing checks only; numeric/group identity comes from Resolve.
pub(super) fn validate_context_request(
    task_id: &str,
    request: &TaskContextRequest,
) -> Result<(), TaskRuntimeError> {
    use crate::model::wire::task::protocol::{CommandPurpose, CommandRequest, ResolveRequest};
    if let TaskUserResolution::Lookup(name) = &request.user {
        ResolveRequest { name: name.clone() }
            .encode()
            .map_err(|_| TaskRuntimeError::Admission)?;
    }
    // BackendDefault has no lookup-name encoding. The resolver must use the
    // explicit current-identity mode; unsupported backends refuse that mode.
    CommandRequest {
        task: task_id.into(),
        command: "admission-context".into(),
        purpose: CommandPurpose::Harness,
        argv: vec!["context-validation".into()],
        cwd: request.cwd.clone(),
        environment: request.environment.clone(),
        uid: 0,
        gid: 0,
        groups: vec![],
    }
    .encode()
    .map_err(|_| TaskRuntimeError::Admission)?;
    Ok(())
}

/// Resolve can add HOME and supplementary groups. Admit the actual effective
/// context, including explicit Agent overlays, before publishing readiness.
pub(super) fn validate_effective_context(
    task_id: &str,
    agent_secret_environment: &BTreeMap<String, SecretValue>,
    context: &TaskCommandContext,
) -> Result<(), TaskRuntimeError> {
    use crate::model::wire::task::protocol::{CommandPurpose, CommandRequest};
    let mut request = CommandRequest {
        task: task_id.to_owned(),
        // Same width as runtime-generated command IDs; not an executable Start.
        command: "00000000-0000-0000-0000-000000000000".into(),
        purpose: CommandPurpose::Harness,
        argv: vec!["context-validation".into()],
        cwd: context.cwd.clone(),
        environment: context.environment.clone(),
        uid: context.uid,
        gid: context.gid,
        groups: context.groups.clone(),
    };
    request.encode().map_err(|_| TaskRuntimeError::Admission)?;
    request.purpose = CommandPurpose::Agent;
    request.environment.extend(
        agent_secret_environment
            .iter()
            .map(|(name, value)| (name.clone(), value.exposed().to_owned())),
    );
    request.encode().map_err(|_| TaskRuntimeError::Admission)?;
    Ok(())
}
