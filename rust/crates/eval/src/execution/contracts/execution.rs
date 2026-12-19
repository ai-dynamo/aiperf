// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native execution contracts: agent secrets, sandbox recipes, workspace
//! overlays, completed-evaluation values, and the injectable Docker provider
//! boundary. The immutable execution-plan and MCP server values live in
//! `crate::model::wire::plan` and `crate::model::wire::mcp`.

mod agent;
mod completed_evaluation;
mod docker_runtime;
mod healthcheck;
mod local_result;
mod openlab_result;
mod recipe;
mod workspace;

pub use agent::{EvalSandboxFactory, HarborAgentContract, SecretProvider};
pub(crate) use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};
pub use completed_evaluation::HarborCompletedEvaluation;
#[cfg(any(unix, test))]
pub use docker_runtime::bind_built_docker_image;
pub use docker_runtime::{
    AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET, BoundedDockerLabels, RUN_LABEL,
    resource_entropy_refusal,
};
pub use docker_runtime::{
    ComposeCacheObservation, ComposeImagePreparation, ComposeProjectId, ContainerLabelProbe,
    DockerAdapterLease, DockerAdapterProcess, DockerAdapterSpawnerRequest, DockerBuildRequest,
    DockerCommandCleanupFence, DockerCommandObservation, DockerCommandSession,
    DockerCommandSessionStartFuture, DockerComposeAdapterSpawnerRequest,
    DockerComposeArchiveRequest, DockerComposeBuildRequest, DockerComposeConfigRequest,
    DockerComposeCopyRequest, DockerComposeDownRequest, DockerComposeExecRequest,
    DockerComposeImageRequest, DockerComposeRuntime, DockerComposeStopRequest,
    DockerComposeUpRequest, DockerCopyRequest, DockerCreateRequest, DockerExecOutput,
    DockerExecRequest, DockerImageEvidence, DockerImageFacts, DockerImageSelection,
    DockerImageStorage, DockerLocalImageIdentity, DockerPushRequest, DockerRemoveRequest,
    DockerRuntime, DockerStartRequest, DockerTagRequest, DockerUnverifiedNativeBinding,
    DriverSessionTrace, ExternalDriverDockerSpawnOperation, ExternalDriverDockerSpawner,
    ExternalDriverSpawnExecutor, OwnedComposeResources, RetainedOutputStream, RetainedVerifierExec,
    RetainedVerifierOutput, StartedExternalDriverDockerSpawn, freeze_docker_image_identity,
    preflight_docker, prepare_external_driver_spawn,
};
pub use docker_runtime::{
    image_facts_template, parse_docker_build_platform, parse_docker_image_facts,
    parse_docker_local_image_inspect, parse_docker_started_image,
    parse_docker_stopped_image_selection,
};
pub use healthcheck::HealthcheckSchedule;
pub use local_result::LocalExecutionResult;
pub use openlab_result::OpenLabExecutionState;
pub use recipe::HarborSandboxRecipe;
pub use workspace::{ImmutablePatch, WorkspaceOverlay};
