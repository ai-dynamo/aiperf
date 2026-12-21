// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/bounded_command_labels.rs"]
mod bounded_command_labels;
#[cfg(feature = "test-util")]
#[path = "integration/bounded_provider_pipes.rs"]
mod bounded_provider_pipes;
#[cfg(feature = "test-util")]
#[path = "integration/command_cancellation.rs"]
mod command_cancellation;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/image_build_identity.rs"]
mod image_build_identity;
#[cfg(feature = "test-util")]
#[path = "integration/image_build_singleflight.rs"]
mod image_build_singleflight;
#[cfg(all(unix, feature = "test-util"))]
#[path = "support/process_fixture.rs"]
mod process_fixture;

#[cfg(all(
    feature = "test-util",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "support/authority_host.rs"]
mod authority_host;
#[cfg(all(
    feature = "test-util",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "integration/authority_process.rs"]
mod authority_process;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/engine_bridge.rs"]
mod engine_bridge;
#[cfg(feature = "test-util")]
#[path = "integration/provider_copy_cleanup.rs"]
mod provider_copy_cleanup;

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/compose_cache.rs"]
mod compose_cache;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/compose_identity.rs"]
mod compose_identity;

#[path = "integration/command_authority_docker.rs"]
mod command_authority_docker;

#[path = "integration/docker_lifecycle.rs"]
mod docker_lifecycle;
#[cfg(feature = "test-util")]
#[path = "support/lifecycle_inputs.rs"]
mod lifecycle_inputs;
#[cfg(feature = "test-util")]
#[path = "integration/lifecycle_threads.rs"]
mod lifecycle_threads;

#[cfg(all(unix, feature = "test-util"))]
#[path = "support/task_mechanism.rs"]
mod mechanism_fixture;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/task_connection.rs"]
mod task_connection;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/task_mechanism.rs"]
mod task_mechanism;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/task_ownership.rs"]
mod task_ownership;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/task_protocol_transport.rs"]
mod task_protocol_transport;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/task_retirement.rs"]
mod task_retirement;

#[cfg(all(
    feature = "test-util",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "integration/native_restore.rs"]
mod native_restore;

#[cfg(all(unix, feature = "test-util"))]
#[path = "support/harbor_inputs.rs"]
mod harbor_inputs;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/verifier_readiness.rs"]
mod verifier_readiness;
