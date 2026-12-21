// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External agents (`agent.kind: external`): a third-party agent
//! command run inside the trial's task container (on the task's authored
//! agent network, which its keyless binding requires to be public) and
//! verified like any native agent, in a fresh verifier container it never
//! controlled.
//!
//! - [`crate::execution::task::binding`]: the keyless model binding (the
//!   reader, moved from the CLI) and the per-task
//!   [`crate::execution::task::binding::admit_task`] admission.
//! - [`crate::execution::environment::external_command`]: the Agent stage — the
//!   command as one terminal exec whose deadline is capped the termination
//!   reserve before the wall (a proven exit 124 with the container kept).
//! - [`run`]: the single-trial driver `aiperf eval run` dispatches to.
//!
//! Authored commands and model bindings require a keyless endpoint. Installed
//! [`provider`] agents instead receive the profile's explicit credential through
//! the redacted secret-environment boundary; setup installers receive no model key.
//!
//! Capture: the agent's model calls never pass through AIPerf, so capture is
//! `missing` and model metrics are `absent`, never zero.

pub mod product;
pub mod provider;
pub mod run;
pub mod terminal;

/// The run-directory profile segment of a command-only external trial.
///
/// A command-only agent has no endpoint profile, so this fixed segment is the
/// trial's only profile identity: it names the `trials/command/...` directory
/// and is the report's profile key for the run.
pub const COMMAND_PROFILE_ID: &str = "command";

#[cfg(test)]
use aiperf_core::clock::test_util::fixture_clock;

#[cfg(all(test, unix))]
use aiperf_core::clock::test_util::frozen_clock;

#[cfg(all(test, unix))]
mod provider_runtime_smoke;

// Internal alias of the run config for this crate's `crate::runs::external_agent::` paths;
// consumers import `crate::capture` directly.
pub(crate) use crate::capture::run_config;
