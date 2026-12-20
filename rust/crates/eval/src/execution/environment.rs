// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-neutral agent environment support for eval.
//!
//! The lifecycle traits live in `aiperf_workloads::agent::api` (agent-owned
//! semantics); the Docker implementation (`DockerAgentEnvironmentFactory` and
//! the sandbox tool dispatcher) lives in `crate::docker`. This crate keeps what
//! has no container-runtime dependency: [`sandbox_commands`], the shell/editor
//! tool command contract every dispatcher shares; [`observation_window`], the
//! bounded observation window both dispatchers give one tool call;
//! [`task_dispatcher`], native
//! tools over the shared task runtime; [`provider_setup`] and
//! [`provider_registration`], the external-agent provider installers and MCP
//! registration; and [`external_command`], the external agent's command
//! stage, which runs the bound command through the same terminal launcher.
//! The netns sidecar lease and its policy live in `crate::capture`.

pub mod external_command;
pub mod observation_window;
pub mod provider_registration;
pub mod provider_setup;
pub mod sandbox_commands;
pub mod task_dispatcher;

#[cfg(test)]
use aiperf_core::clock::test_util::frozen_clock;

#[cfg(test)]
use aiperf_core::clock::test_util::paused_clock;
#[cfg(test)]
mod test_clock;
