// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical construction inputs for actual lifecycle thread fixtures.

use aiperf_eval::docker::DockerAgentEnvironmentFactoryConfig;
use aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec;
use std::time::Duration;

pub(super) fn config() -> DockerAgentEnvironmentFactoryConfig {
    DockerAgentEnvironmentFactoryConfig {
        worker_id: "worker_0".to_owned(),
        open_timeout: Duration::from_secs(30),
        close_timeout: Duration::from_secs(30),
        observation_bytes: 10_000,
    }
}

pub(super) fn spec(image: &str) -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: image.to_owned(),
        workdir: "/testbed".to_owned(),
        environment: Default::default(),
        secret_environment: Default::default(),
        network_lease: "none".to_owned(),
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: None,
    }
}
