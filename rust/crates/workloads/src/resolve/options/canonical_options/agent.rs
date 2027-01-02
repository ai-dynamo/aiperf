// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live-agent `benchmark.agent` authoring decode.
//!
//! The wire [`Agent`] is a strict protocol-v2 DTO; the Config-v2 `agent:`
//! block decodes through [`ConfigAgent`], which accepts exactly the
//! documented authoring spellings (snake_case keys, no aliases; the
//! `environment`/`trajectory`/`retry`/`delegation` members default like the
//! wire model's serde defaults) and then materializes the wire value. This
//! keeps the wire type free of authoring-facing decode defaults while the
//! section rides the YAML layer as one typed sourced operation
//! (`DocumentSection::Agent`; the metadata/gpuTelemetry precedent — the
//! section has no CLI twin and no per-field sweep axes).

use aiperf_core::config::model::agent::{
    Agent, AgentDelegationConfig, AgentEnvironmentConfig, AgentEnvironmentKind, AgentKind,
    AgentLimitsConfig, AgentRetryConfig, AgentSamplingConfig,
};
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_macros::ConfigDecodeKeys;
use serde::Deserialize;

/// The `agent:` block's authoring decode shape: same keys, same
/// required/default members as the wire [`Agent`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigAgent {
    /// Agent kind (`native`; `external` is refused at validation).
    kind: AgentKind,
    /// The built preset the session loop runs.
    preset: AgentPresetId,
    /// Session limits; `model_calls` is required.
    limits: ConfigAgentLimits,
    /// Sampling policy; both members are required.
    sampling: AgentSamplingConfig,
    /// Explicit finite physical-call retry policy.
    #[serde(default)]
    retry: Option<AgentRetryConfig>,
    /// Session environment (`none` by default).
    #[serde(default)]
    environment: ConfigAgentEnvironment,
    /// Trajectory recording mode (`off` by default).
    #[serde(default)]
    trajectory: TrajectoryMode,
    /// Delegation policy; absent disables the preset's `delegate` tool.
    #[serde(default)]
    delegation: Option<AgentDelegationConfig>,
}

/// The `agent.limits` authoring section: `model_calls` required, the rest
/// authored-or-default like the wire [`AgentLimitsConfig`].
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
struct ConfigAgentLimits {
    /// Planned model calls; the session's `num_turns`.
    model_calls: u32,
    /// Wall-clock session limit in seconds.
    #[serde(default)]
    wall_time_seconds: Option<f64>,
    /// Per-command timeout in seconds.
    #[serde(default)]
    command_timeout_seconds: Option<f64>,
    /// Context-window size in tokens for the pre-issue projection and the
    /// summarization triggers.
    #[serde(default)]
    context_tokens: Option<u32>,
    /// Harbor terminus_2 `enable_summarize` (the preset default otherwise).
    #[serde(default)]
    enable_summarize: Option<bool>,
    /// Harbor terminus_2 `proactive_summarization_threshold`; 0 disables
    /// the proactive trigger (the preset default otherwise).
    #[serde(default)]
    proactive_summarization_threshold: Option<u32>,
    /// Consecutive format errors that stop the session.
    #[serde(default)]
    consecutive_format_errors: Option<u32>,
    /// How many `Shared` tool calls one turn may run concurrently; absent keeps
    /// the preset default of one, the reference-comparable serial
    /// configuration.
    #[serde(default)]
    max_parallel_tool_calls: Option<u32>,
}

/// The `agent.environment` authoring section: every member defaults like the
/// wire [`AgentEnvironmentConfig`].
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigAgentEnvironment {
    /// The environment backend (`none` by default).
    #[serde(default)]
    kind: AgentEnvironmentKind,
    /// The explicit Docker opt-in required for `kind: docker`.
    #[serde(default)]
    allow_docker: bool,
    /// The image every session's sandbox runs.
    #[serde(default)]
    image: Option<String>,
    /// The absolute working directory commands start in.
    #[serde(default)]
    workdir: Option<String>,
    /// The container user commands run as.
    #[serde(default)]
    user: Option<String>,
    /// CPU bound in milli-CPUs.
    #[serde(default)]
    cpus_millis: Option<u32>,
    /// Memory bound in bytes.
    #[serde(default)]
    memory_bytes: Option<u64>,
}

impl ConfigAgent {
    /// Materialize the wire value, applying the authoring defaults the wire
    /// DTO omits.
    pub fn into_agent(self) -> Agent {
        Agent {
            kind: self.kind,
            preset: self.preset,
            limits: AgentLimitsConfig {
                model_calls: self.limits.model_calls,
                wall_time_seconds: self.limits.wall_time_seconds,
                command_timeout_seconds: self.limits.command_timeout_seconds,
                context_tokens: self.limits.context_tokens,
                enable_summarize: self.limits.enable_summarize,
                proactive_summarization_threshold: self.limits.proactive_summarization_threshold,
                consecutive_format_errors: self.limits.consecutive_format_errors,
                max_parallel_tool_calls: self.limits.max_parallel_tool_calls,
            },
            sampling: self.sampling,
            retry: self.retry,
            environment: AgentEnvironmentConfig {
                kind: self.environment.kind,
                allow_docker: self.environment.allow_docker,
                image: self.environment.image,
                workdir: self.environment.workdir,
                user: self.environment.user,
                cpus_millis: self.environment.cpus_millis,
                memory_bytes: self.environment.memory_bytes,
            },
            trajectory: self.trajectory,
            delegation: self.delegation,
        }
    }
}
