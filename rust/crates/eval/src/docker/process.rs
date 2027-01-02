// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker-backed execution for conventional native task directories.

#[cfg(test)]
mod harbor_docker_tests;

mod bounded_io;
mod trial_cleanup;

mod cli_runtime;
mod commands;
#[cfg(unix)]
mod compose_cache;
#[cfg(unix)]
mod compose_image;
mod compose_image_inventory;
mod container_create;
mod daemon_storage;
mod exec_driver;
mod image_archive;
mod openlab_evidence;
mod rewards;
mod sandbox;
mod sessions;
#[cfg(test)]
mod tests;

use super::docker_runtime::preflight_compose_configuration;
use super::multi_step::{BenchmarkStepSession, execute_benchmark_steps};
use super::{
    ComposeProjectId, ContainerLabelProbe, DockerAdapterLease, DockerAdapterProcess,
    DockerAdapterSpawnerRequest, DockerBuildRequest, DockerComposeAdapterSpawnerRequest,
    DockerComposeArchiveRequest, DockerComposeBuildRequest, DockerComposeConfigRequest,
    DockerComposeCopyRequest, DockerComposeDownRequest, DockerComposeExecRequest,
    DockerComposeRuntime, DockerComposeStopRequest, DockerComposeUpRequest, DockerCopyRequest,
    DockerCreateRequest, DockerExecOutput, DockerExecRequest, DockerPushRequest,
    DockerRemoveRequest, DockerRuntime, DockerStartRequest, DockerTagRequest,
    DockerUnverifiedNativeBinding, EvalExecutionError, EvalExecutionPhase,
    ExternalDriverDockerSpawnOperation, ExternalDriverDockerSpawner, ExternalDriverSpawnExecutor,
    HarborSandboxRecipe, LocalExecutionResult, MultiStepExecutionResult, SecretProvider,
    preflight_docker, prepare_external_driver_spawn, resolve_native_graph_adapter_authorization,
};
use super::{
    artifacts::{
        Deadline, collect_artifacts_bounded, collect_service_artifacts, collect_service_evidence,
        transfer_artifacts_bounded,
    },
    compose::project::ComposeProjectLease,
    local_process::{configure_adapter_process_group, spawn_adapter_child},
    task_environment::{ServiceArchiveRequest, ServiceExecRequest, TaskEnvironmentLease},
};
pub(crate) use crate::bounded_docker_labels;
use crate::docker::runtime::{resolve_environment, resolve_phase_environment};
use crate::docker::{
    ArtifactDigest, ClassifiedTrialFailure, ModelEndpointIsolationProof, ProviderCapability,
    ProviderProfile,
};
use crate::execution::contracts::adapter_supervision::AuthorizedExternalDriverSpawn;
use crate::execution::contracts::execution::{DockerCommandCleanupFence, DockerLocalImageIdentity};
use crate::model::report::vocabulary::CauseCode;
use crate::model::wire::package::ModelSecretId;
use crate::model::wire::plan::{
    BenchmarkExecutionPlan, BenchmarkStepPlan, shared_workdir_conflicts_reserved_verifier_path,
    verifier_artifact_target_collision,
};
use crate::model::wire::verifier::{RewardDocument, VerifierMode};
use crate::source::import::HarborTaskPackage;
use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::clock::real_clock::RealClock;
use async_trait::async_trait;
use std::collections::BTreeSet;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
// Only the Docker process test modules, through their `use super::*`, use these.
#[cfg(test)]
use std::cell::{Cell, RefCell};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    rc::Rc,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, SyncSender, TrySendError, sync_channel},
    },
    thread,
    time::Duration,
};
#[cfg(unix)]
use std::{os::unix::fs::PermissionsExt, os::unix::process::CommandExt};
use tempfile::{NamedTempFile, TempDir};
use tokio::{io::AsyncReadExt, process::Command as TokioCommand};
#[cfg(windows)]
use windows_sys::Win32::{
    Foundation::{ERROR_BROKEN_PIPE, ERROR_NO_DATA, ERROR_PIPE_NOT_CONNECTED},
    System::Pipes::PeekNamedPipe,
};

const MAX_DOCKER_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;

type DockerCommandCleanup = Arc<DockerCommandCleanupFence>;

/// Original process owners exposed only to their external integration proofs.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod process_probe {
    pub use super::cli_runtime::build_image_id_singleflight;
    pub use super::commands::{
        compose_ownership_filters, compose_service_container, docker_exec_captured,
        docker_exec_captured_async, docker_output_command_bounded, docker_output_stream_bounded,
        docker_output_stream_bounded_tail, is_exact_missing_image_diagnostic,
        spawn_host_command_retried,
    };
    #[cfg(unix)]
    pub use super::compose_cache::Observation;
    #[cfg(unix)]
    pub use super::compose_image::host_main_image_reference;
    pub use super::container_create::{ContainerWorkspace, create_planned_container};
    pub use super::exec_driver::{docker_exec_command_bounded, reports_absent_resource};
    pub use super::trial_cleanup::{HostSecretProvider, run_healthcheck_with_deadline};
    pub use crate::docker::command_timeout::{
        ProcessGroup, drain_frames, parse_group, read_group, validate_authority_inspect,
    };
    #[cfg(unix)]
    pub use crate::docker::engine_exec::{
        InterruptiblePipe, StreamCapture, check_config_headers, exchange,
    };
}

use self::bounded_io::*;
#[cfg(test)]
use self::cli_runtime::*;
use self::commands::*;
use self::container_create::*;
use self::exec_driver::*;
use self::openlab_evidence::*;
use self::rewards::*;
use self::sessions::*;
use self::trial_cleanup::*;

pub use self::cli_runtime::DockerCliRuntime;
pub use self::commands::docker_container_ids_by_label;
pub use self::commands::docker_network_ids_by_label;
pub(super) use self::commands::spawn_host_command_retried_async;
pub(super) use self::commands::{
    PendingCapturedDockerExec, docker_exec_arguments, docker_exec_captured_async,
    schedule_captured_docker_cleanup,
};
pub use self::commands::{RunLabelSweepError, sweep_run_label};
pub use self::container_create::{
    validated_verifier_exit_status, verifier_command, verifier_script_permissions_command,
};
pub use self::exec_driver::TERMINAL_DOCKER_CLEANUP_NS;
pub use self::rewards::read_reward_archive_evidence_with_runtime;
pub use self::sandbox::DockerProcessSandbox;
pub(crate) use crate::execution::contracts::BoundedDockerLabels;
#[cfg(test)]
pub(crate) use crate::execution::task_image::build_bound_task_image_for;
pub(crate) use crate::execution::task_image::{
    build_bound_task_image, classify_docker_build_failure, prepare_prebuilt_task_image,
    standard_task_roots,
};
