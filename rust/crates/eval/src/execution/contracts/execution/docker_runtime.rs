// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Redacted, injectable Docker command contracts for benchmark execution.

mod cleanup_fence;
mod command_authority;
mod command_requests;
mod compose_cache;
mod compose_requests;
#[cfg(test)]
mod driver_session_trace_tests;
mod external_driver;
#[cfg(test)]
mod image_facts_tests;
mod image_identity;
#[cfg(test)]
mod image_identity_tests;
mod labels;
mod runtime_traits;
#[cfg(test)]
mod shared_reap_tests;

use super::{EnvName, SecretValue};
use crate::execution::contracts::adapter_supervision::CancelReason;
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use crate::model::wire::package::{ModelSecretId, NativeGraphPackagePlan};
use crate::model::wire::plan::{BenchmarkExecutionPlan, ComposeServiceName, ProviderCapabilities};
use crate::source::import::HarborTaskPackage;
use aiperf_core::clock::Clock;
use aiperf_core::clock::real_clock::RealClock;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use async_trait::async_trait;
use std::rc::Rc;
use std::{
    collections::BTreeMap,
    future::Future,
    io::Read,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};

#[cfg(test)]
use self::command_requests::SHARED_CONTAINER_REAP_BOUND;
#[cfg(test)]
use self::image_identity::IMAGE_FACTS_MAX_BYTES;

pub use self::cleanup_fence::DockerCommandCleanupFence;
pub use self::command_authority::{AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET};
pub use self::command_requests::{
    DockerAdapterLease, DockerAdapterProcess, DockerAdapterSpawnerRequest, DockerBuildRequest,
    DockerCommandObservation, DockerCommandSession, DockerCommandSessionStartFuture,
    DockerCopyRequest, DockerCreateRequest, DockerExecOutput, DockerExecRequest, DockerPushRequest,
    DockerRemoveRequest, DockerStartRequest, DockerTagRequest, RetainedOutputStream,
    RetainedVerifierExec, RetainedVerifierOutput,
};
pub use self::compose_cache::{ComposeCacheObservation, ComposeImagePreparation};
pub use self::compose_requests::{
    ComposeProjectId, DockerComposeAdapterSpawnerRequest, DockerComposeArchiveRequest,
    DockerComposeBuildRequest, DockerComposeConfigRequest, DockerComposeCopyRequest,
    DockerComposeDownRequest, DockerComposeExecRequest, DockerComposeImageRequest,
    DockerComposeStopRequest, DockerComposeUpRequest, OwnedComposeResources,
};
pub use self::external_driver::prepare_external_driver_spawn;
pub use self::external_driver::{
    DriverSessionTrace, ExternalDriverDockerSpawnOperation, ExternalDriverDockerSpawner,
    ExternalDriverSpawnExecutor, StartedExternalDriverDockerSpawn,
};
#[cfg(any(unix, test))]
pub use self::image_identity::bind_built_docker_image;
pub use self::image_identity::{
    DockerImageEvidence, DockerImageFacts, DockerImageSelection, DockerLocalImageIdentity,
    DockerUnverifiedNativeBinding, freeze_docker_image_identity,
};
pub use self::image_identity::{
    image_facts_template, parse_docker_build_platform, parse_docker_image_facts,
    parse_docker_local_image_inspect, parse_docker_started_image,
    parse_docker_stopped_image_selection,
};
pub use self::labels::{BoundedDockerLabels, RUN_LABEL, resource_entropy_refusal};
pub use self::runtime_traits::{
    ContainerLabelProbe, DockerComposeRuntime, DockerImageStorage, DockerRuntime, preflight_docker,
};
