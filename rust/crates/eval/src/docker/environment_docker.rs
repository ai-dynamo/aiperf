// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Docker half of the eval agent environment: [`DockerAgentEnvironmentFactory`]
//! opens one sealed task container per environment over the merged per-call
//! command authority, and [`SandboxToolDispatcher`] runs the agent loop's tool
//! calls inside it.
//!
//! The provider-neutral half of the environment — the shell/editor command
//! contract, the task-runtime dispatcher, provider setup and the external
//! agent's command stage — stays in `aiperf-eval-execution`.

pub mod agent_environment;
pub mod sandbox_dispatcher;

pub use agent_environment::{
    DockerAgentEnvironment, DockerAgentEnvironmentFactory, DockerAgentEnvironmentFactoryConfig,
    docker_daemon_answers,
};
pub use sandbox_dispatcher::SandboxToolDispatcher;
