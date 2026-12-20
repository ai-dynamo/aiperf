// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task binding and provider-neutral eval execution over the
//! `crate::execution` boundary: artifact collection and transfer, guarded
//! Compose policy and project leases, the local process sandbox, multi-step
//! execution, task-environment leases, Docker preflight, the Harbor evaluation
//! coordinator, paired baseline comparison, the neutral agent environment, and
//! bound eval tasks with their Open Lab overlay contracts.
//!
//! Nothing here constructs the Docker CLI runtime; the Docker provider crate
//! implements the injected `DockerRuntime`/`DockerComposeRuntime` traits.

pub mod artifacts;
pub mod command_authority;
pub mod compose;
pub mod contracts;
pub mod coordinator;
pub mod docker_runtime;
pub mod environment;
pub mod external_terminal;
pub mod local_process;
pub mod multi_step;
pub mod openlab;
pub mod semantic;
#[cfg(test)]
mod shared_execution_tests;
pub mod task;
pub mod task_custody;
pub mod task_environment;
pub mod task_image;
pub mod task_runtime;

// Internal aliases of the contracts surface and the execution-error vocabulary
// for this crate's `crate::execution::` and `super::` paths; consumers import
// `crate::execution::contracts` and `crate::model` directly.
pub(crate) use crate::execution::contracts::execution::*;
pub(crate) use crate::execution::contracts::*;

pub(crate) use crate::model::core::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity, TrialDefinition,
    TrialDefinitionError, TrialId, TrialLimits,
};
#[cfg(test)]
pub(crate) use crate::model::core::{EvalTaskRef, ScoreVersion};
pub(crate) use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;
pub(crate) use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

pub use artifacts::Deadline;
pub use artifacts::{collect_artifacts, transfer_artifacts};
pub use coordinator::{
    HarborEvaluationCoordinator, HarborEvaluationError, HarborLifecycleAgentContract,
    HarborLifecycleRequest, HarborLifecycleScoreRequest, HarborLocalEvaluationRequest,
};
pub use docker_runtime::{
    ComposePreflightRequest, preflight_compose_configuration,
    resolve_native_graph_adapter_authorization,
};
pub use local_process::{
    LocalAdapterSpawner, LocalProcessSandbox, MaterializedSandbox, ProcessOutput, SandboxRole,
};
pub use multi_step::{MultiStepExecutionResult, StepExecutionResult};
