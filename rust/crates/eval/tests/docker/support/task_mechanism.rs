// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared task specification and admission inputs for real CLI fixtures.

use crate::execution::task_runtime::{PreparedTaskOpen, TaskAdmissionRequest, TaskMechanism};
use crate::model::wire::task::runtime::{TaskRole, TaskRuntimeError};
use aiperf_eval::docker::task_mechanism::DockerTaskMechanism;
use aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec;

pub(super) fn spec(image: &str) -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: image.to_owned(),
        workdir: "/work".to_owned(),
        environment: Default::default(),
        secret_environment: Default::default(),
        network_lease: "none".to_owned(),
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: None,
    }
}

#[cfg(unix)]
pub(super) fn admit(
    mechanism: &DockerTaskMechanism,
    spec: &ResolvedEnvironmentSpec,
    task_id: &str,
) -> Result<PreparedTaskOpen, TaskRuntimeError> {
    mechanism.admit(TaskAdmissionRequest {
        source_install: None,
        topology: None,
        spec,
        label: &aiperf_workloads::agent::api::environment::EnvLabel::new("runlab1")
            .expect("valid label"),
        task_id,
        role: TaskRole::Agent,
        execution: None,
    })
}
