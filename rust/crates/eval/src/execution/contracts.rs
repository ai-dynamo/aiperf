// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evaluation contracts shared by every eval execution crate: the injectable
//! Docker provider boundary, adapter supervision, external termination,
//! resolved trial and suite values, verifier regrade results, and the
//! Shared-execution evidence receipt cluster.
//!
//! Harbor task package import, acquisition and normalization live in
//! `aiperf-eval-source::import`; this crate consumes its imported-task values
//! directly from that owner and re-exports nothing.
//!
//! The pure value vocabulary (execution plans, phase policies, package and
//! dataset lock values, the eval run wire documents, task topology/protocol/
//! runtime values, artifact stores, trial records, evidence events, verifier
//! reward/mode values and journal events) lives in `aiperf-eval-model::wire`;
//! nothing here re-exports it.
//!
//! Nothing here launches Docker, owns a registry, or drives a live model; the
//! execution, provider, and composition crates build on these values and
//! traits.

pub mod adapter_protocol;
pub mod adapter_supervision;
pub mod capture_evidence;
pub mod compose_images;
pub mod evidence;
pub mod execution;
pub mod external_driver;
pub mod resolved_trial;
pub mod terminal_identity;
pub mod terminal_result;
pub mod verifier;

pub use evidence::{
    FrozenTrialBundle, FrozenTrialError, SharedVerifierExecutionReceiptError,
    SharedVerifierExecutionReceiptV1,
};
pub use execution::{
    BoundedDockerLabels, ComposeProjectId, DockerAdapterLease, DockerAdapterProcess,
    DockerAdapterSpawnerRequest, DockerBuildRequest, DockerComposeAdapterSpawnerRequest,
    DockerComposeArchiveRequest, DockerComposeBuildRequest, DockerComposeConfigRequest,
    DockerComposeCopyRequest, DockerComposeDownRequest, DockerComposeExecRequest,
    DockerComposeRuntime, DockerComposeStopRequest, DockerComposeUpRequest, DockerCopyRequest,
    DockerCreateRequest, DockerExecOutput, DockerExecRequest, DockerImageEvidence,
    DockerImageFacts, DockerLocalImageIdentity, DockerRemoveRequest, DockerRuntime,
    DockerStartRequest, DockerUnverifiedNativeBinding, EvalSandboxFactory,
    ExternalDriverDockerSpawnOperation, ExternalDriverDockerSpawner, ExternalDriverSpawnExecutor,
    HarborAgentContract, HarborCompletedEvaluation, HarborSandboxRecipe, ImmutablePatch,
    LocalExecutionResult, OwnedComposeResources, RetainedOutputStream, RetainedVerifierExec,
    RetainedVerifierOutput, SecretProvider, StartedExternalDriverDockerSpawn, WorkspaceOverlay,
    freeze_docker_image_identity, preflight_docker,
};
pub use verifier::{RegradeError, RegradeRequest, VerifierResult, regrade};
