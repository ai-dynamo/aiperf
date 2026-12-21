// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Docker CLI provider for eval execution: `DockerCliRuntime` (the
//! `DockerRuntime`/`DockerComposeRuntime` implementation), bounded Docker
//! command sessions and the embedded static command-proof authority, the
//! engine exec bridge, the `DockerProcessSandbox` (task images, sessions,
//! verifier runs, rewards), the effect-only Docker `TaskMechanism` adapter
//! beneath the shared task runtime, and the Docker agent environment:
//! `DockerAgentEnvironmentFactory` opens one sealed task container per
//! environment over the per-call command authority, and
//! `SandboxToolDispatcher` runs the agent loop's tool calls inside it.

mod command_timeout;
mod daemon_identity;
#[cfg(all(unix, any(test, feature = "test-util")))]
#[expect(
    clippy::expect_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod daemon_view;
#[cfg(unix)]
mod engine_exec;
#[cfg(not(unix))]
#[path = "docker/engine_exec_nonunix.rs"]
mod engine_exec;
pub mod environment_docker;
mod networks;
mod process;
pub mod runtime;
#[cfg(all(unix, any(test, feature = "test-util")))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod task_fixture;
pub mod task_mechanism;
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use aiperf_test_support::isolation as test_isolation;

/// Maximum retained Docker command/inspection output; shared by both transports.
pub(crate) const MAX_DOCKER_COMMAND_OUTPUT_BYTES: usize = 1024 * 1024;

// Internal aliases of the contracts, execution-error vocabulary and
// provider-agnostic execution surfaces for this crate's `crate::`/`super::` paths; consumers import those crates
// directly.
pub(crate) use crate::execution::contracts::execution::*;
pub(crate) use crate::execution::*;
pub(crate) use crate::execution::{
    artifacts, docker_runtime, local_process, multi_step, task_environment,
};
pub(crate) use crate::model::wire::execution_error::{
    ClassifiedTrialFailure, EvalExecutionError, EvalExecutionPhase,
};

pub(crate) use crate::model::provider::{
    ModelEndpointIsolationProof, ProviderCapability, ProviderProfile,
};
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;
pub(crate) use aiperf_workloads::agent::api::environment::{EnvName, SecretValue};

pub use command_timeout::{
    append_authority_mounts, append_workspace_bind, command_authority_available,
};
pub use environment_docker::{
    DockerAgentEnvironment, DockerAgentEnvironmentFactory, DockerAgentEnvironmentFactoryConfig,
    SandboxToolDispatcher, docker_daemon_answers,
};
pub use networks::PUBLIC_NETWORK_LEASE;
#[cfg(any(test, feature = "test-util"))]
pub use process::process_probe;
pub use process::{
    DockerCliRuntime, DockerProcessSandbox, RunLabelSweepError, TERMINAL_DOCKER_CLEANUP_NS,
    docker_container_ids_by_label, docker_network_ids_by_label, sweep_run_label,
    validated_verifier_exit_status, verifier_command, verifier_script_permissions_command,
};

#[cfg(test)]
use aiperf_core::clock::test_util::frozen_clock;
#[cfg(test)]
use aiperf_core::clock::test_util::paused_clock;
#[cfg(test)]
mod test_clock;
